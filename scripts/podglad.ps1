# Podgląd predykcji modelu na zbiorach testowych - jedna komenda, sama otwiera przeglądarkę.
#
#   .\scripts\podglad.ps1                     # wszystkie 3 zbiory, próg 0.5
#   .\scripts\podglad.ps1 -Prog 0.7           # inny próg (model się nie liczy drugi raz)
#   .\scripts\podglad.ps1 -Zbior barlicki     # tylko jeden zbiór: chinese | barlicki | extra
#   .\scripts\podglad.ps1 -Model runs\...\checkpoints\best_loss.pt
param(
    [double]$Prog = 0.5,
    [ValidateSet("wszystkie", "chinese", "barlicki", "extra")][string]$Zbior = "wszystkie",
    [string]$Model = "runs\laptop_test\chinese_resunet3d_varB\checkpoints\best_dicef1.pt",
    [string]$Split = "test"
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$python = ".venv\Scripts\python.exe"

$zbiory = [ordered]@{
    chinese  = $null  # zbiór, na którym model był uczony (z configu)
    barlicki = "datasets\barlicki\06_zbior_koncowy\main\manifest.json"
    extra    = "datasets\barlicki\06_zbior_koncowy\test_extra\manifest.json"
}
if ($Zbior -ne "wszystkie") { $zbiory = [ordered]@{ $Zbior = $zbiory[$Zbior] } }

foreach ($nazwa in $zbiory.Keys) {
    $argumenty = @("scripts\visualize_predictions.py", "--checkpoint", $Model, "--split", $Split,
                   "--threshold", $Prog.ToString([cultureinfo]::InvariantCulture), "--open")
    if ($zbiory[$nazwa]) { $argumenty += @("--manifest", $zbiory[$nazwa]) }
    & $python @argumenty
    if ($LASTEXITCODE -ne 0) { throw "Podgląd dla '$nazwa' nie powiódł się" }
    Write-Host ""
}
