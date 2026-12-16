<#
.SYNOPSIS
  Testowa nauka JEDNEGO modelu na laptopie: 3D Res U-Net, zbiór Chinese, wariant B - dokładnie
  ten sam przebieg co bieg nr 2 planu (scripts/run_plan.py, docs/plan_nauki.md).

.DESCRIPTION
  Ustawienia identyczne z planem: 200 epok, walidacja co 2 epoki, early stopping 50 walidacji,
  modele best_loss / best_dicef1 / last, 9 ewaluacji (Chinese test, Barlicki test, test_extra),
  Comet (workspace jvsin, projekt kidney-master-thesis) z dodatkowym tagiem "laptop".
  Wyniki: runs\laptop_test\chinese_resunet3d_varB\ (osobno od prawdziwego planu runs\plan3d).

  Czas: maks. ok. 6 h nauki + ok. 10 min ewaluacji (RTX 5070 Laptop).
  W trakcie skrypt blokuje usypianie systemu (tylko dopóki działa). Laptop musi być podłączony
  do zasilania i NIE wolno zamykać klapy (zamknięcie klapy może uśpić komputer mimo blokady).

  Przerwanie (Ctrl+C, restart) nie psuje niczego: ponowne uruchomienie tego samego skryptu wznawia
  naukę z checkpoints\last.pt w tym samym eksperymencie Comet.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\scripts\run_laptop_test.ps1            # nauka
  powershell -ExecutionPolicy Bypass -File .\scripts\run_laptop_test.ps1 -DryRun    # tylko kontrola
  powershell -ExecutionPolicy Bypass -File .\scripts\run_laptop_test.ps1 -NoComet   # bez Comet

.PARAMETER DryRun
  Tylko kontrola danych, GPU i Comet oraz podgląd biegu - bez nauki.
.PARAMETER NoComet
  Nauka bez wysyłania do Comet (wszystko zostaje lokalnie).
#>
param(
    [switch]$DryRun,
    [switch]$NoComet
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location -Path $repo
$python = Join-Path $repo ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { Write-Host "Brak $python - utworz srodowisko .venv" -ForegroundColor Red; exit 1 }

$env:PYTHONIOENCODING = "utf-8"
$planArgs = @("scripts\run_plan.py", "--out-dir", "runs\laptop_test", "--sources", "chinese", "--variants", "B",
              "--models", "resunet3d", "--num-workers", "4")
if ($NoComet) { $planArgs += "--no-comet" } else { $planArgs += @("--comet-tags", "laptop") }

Write-Host "`n=== Kontrola danych, GPU i Comet" -ForegroundColor Cyan
& $python scripts\run_plan.py --check-data @(if ($NoComet) { "--no-comet" })
if ($LASTEXITCODE -ne 0) { Write-Host "Kontrola nie przeszla - przerwano." -ForegroundColor Red; exit 1 }
& $python @planArgs --dry-run

if ($DryRun) { Write-Host "`n-DryRun: bez nauki." -ForegroundColor Yellow; exit 0 }

# blokada usypiania na czas nauki (ES_CONTINUOUS | ES_SYSTEM_REQUIRED); znika po zakonczeniu skryptu
Add-Type -Namespace Win32 -Name Power -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
"@
[Win32.Power]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null

Write-Host "`n=== Start nauki $(Get-Date -Format 'yyyy-MM-dd HH:mm') - wyniki: runs\laptop_test\chinese_resunet3d_varB" -ForegroundColor Cyan
try {
    & $python @planArgs
    $code = $LASTEXITCODE
} finally {
    [Win32.Power]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null  # zdjecie blokady
}

Write-Host "`n=== Koniec $(Get-Date -Format 'yyyy-MM-dd HH:mm') (kod $code)" -ForegroundColor Cyan
Write-Host "Wyniki:  runs\laptop_test\chinese_resunet3d_varB\  (history.csv, eval\, logs\, checkpoints\)"
Write-Host "Tabela:  runs\laptop_test\plan_results.csv"
if (-not $NoComet) { Write-Host "Comet:   https://www.comet.com/jvsin/kidney-master-thesis  (tagi: plan3d, laptop)" }
exit $code
