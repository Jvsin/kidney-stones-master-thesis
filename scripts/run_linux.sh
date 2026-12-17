#!/usr/bin/env bash
# Uruchamianie planu nauki (scripts/run_plan.py) na Linuksie bez nadzoru.
# Instrukcja krok po kroku: docs/instalacja_linux.md
#
#   bash scripts/run_linux.sh --tests              testy treningowe (63 passed)
#   bash scripts/run_linux.sh --check              kontrola danych, GPU, Comet + podgląd planu (nic nie liczy)
#   bash scripts/run_linux.sh --test               bieg próbny ok. 10 min (runs/test_plan), na pierwszym planie
#   bash scripts/run_linux.sh --start [--autostart] [--gpu N] [-- ARGUMENTY run_plan.py]
#                                                  start całego planu W TLE (przeżywa zamknięcie terminala,
#                                                  wylogowanie, rozłączenie SSH); --autostart = wznowienie po restarcie
#   bash scripts/run_linux.sh --status             czy działa, ostatnie linie logu, GPU
#   bash scripts/run_linux.sh --log                podgląd logu na żywo (Ctrl+C kończy PODGLĄD, nie naukę)
#   bash scripts/run_linux.sh --stop               zatrzymanie nauki (wznowienie: znowu --start)
#   bash scripts/run_linux.sh --no-autostart       usunięcie wpisu autostartu z crontab
#
# Model 2.5D (U-Net3+) jako DRUGI, niezależny plan - może działać równolegle z planem 3D na tej samej karcie.
# Każda komenda powyżej z dopiskiem --plan 25d dotyczy tylko planu 2.5D (osobny log, blokada, autostart):
#   bash scripts/run_linux.sh --test --plan 25d               bieg próbny 2.5D (1 epoka + ewaluacje, ok. 15 min)
#   bash scripts/run_linux.sh --start --plan 25d --autostart  12 treningów 2.5D w tle -> runs/plan25d
#   bash scripts/run_linux.sh --status --plan 25d             (--log / --stop --plan 25d analogicznie)
#
# Przykłady argumentów run_plan.py po "--":  -- --sources chinese      -- --variants A B
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
VPY="$REPO/.venv/bin/python"
RUNS="$REPO/runs"

# Który plan: 3d (domyślny) albo 25d. Proces w tle dziedziczy wybór przez KIDNEY_PLAN.
PLAN="${KIDNEY_PLAN:-3d}"
prev=""
for arg in "$@"; do
  [[ "$arg" == "--" ]] && break
  [[ "$prev" == "--plan" ]] && PLAN="$arg"
  prev="$arg"
done
case "$PLAN" in
  3d)  SFX="" ;  PLAN_ARGS=() ;;
  25d) SFX="_25d"; PLAN_ARGS=(--models unet3plus25d) ;;   # run_plan.py: runs/plan25d, tag Comet plan25d
  *) printf '\033[31m[BŁĄD]\033[0m --plan: 3d albo 25d, podano "%s"\n' "$PLAN" >&2; exit 1 ;;
esac
export KIDNEY_PLAN="$PLAN"
LOG="$RUNS/run_linux$SFX.log"      # konsola całego planu (dopisywana przy każdym starcie)
PIDF="$RUNS/run_linux$SFX.pid"
LOCK="$RUNS/run_linux$SFX.lock"    # osobna blokada: plan 3D i 2.5D mogą działać jednocześnie
ARGSF="$RUNS/run_linux$SFX.args"   # argumenty zapamiętane dla autostartu
CRON_TAG="# kidney-stones-autostart$SFX"   # wpisy crontab rozróżniane po końcówce linii

ok()   { printf '\033[32m[OK ]\033[0m %s\n' "$*"; }
info() { printf '\033[36m[...]\033[0m %s\n' "$*"; }
warn() { printf '\033[33m[UWAGA]\033[0m %s\n' "$*"; }
die()  { printf '\033[31m[BŁĄD]\033[0m %s\n' "$*" >&2; exit 1; }

[[ -x "$VPY" ]] || die "Brak $VPY - najpierw: bash scripts/setup_linux.sh"
mkdir -p "$RUNS"
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8

default_workers() { local n; n=$(nproc 2>/dev/null || echo 8); n=$(( n / 2 )); (( n < 2 )) && n=2; (( n > 8 )) && n=8; echo "$n"; }

running_pid() {   # PID działającego planu albo nic
  [[ -f "$PIDF" ]] || return 0
  local p; p=$(cat "$PIDF")
  # kill -0 nie wystarczy: po restarcie ten sam PID może mieć zupełnie inny proces
  if [[ -n "$p" ]] && kill -0 "$p" 2>/dev/null && tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q -- "--_worker"; then
    echo "$p"
  fi
}

remove_autostart() {
  if crontab -l 2>/dev/null | grep -q "$CRON_TAG\$"; then
    { crontab -l 2>/dev/null | grep -v "$CRON_TAG\$" || true; } | crontab -
    ok "Usunięto autostart z crontab"
  fi
}

install_autostart() {
  command -v crontab >/dev/null || { warn "Brak crontab - autostart po restarcie niedostępny"; return; }
  local line="@reboot sleep 180 && /usr/bin/env bash \"$REPO/scripts/run_linux.sh\" --resume --plan $PLAN >> \"$LOG\" 2>&1 $CRON_TAG"
  { crontab -l 2>/dev/null | grep -v "$CRON_TAG\$" || true; echo "$line"; } | crontab -
  ok "Autostart (plan $PLAN): po restarcie komputera nauka wznowi się sama (po 3 min). Usunięcie: --no-autostart --plan $PLAN"
}

session_checks() {
  # wylogowanie: logind może zabijać procesy użytkownika (na Ubuntu domyślnie NIE)
  local kill; kill=$(grep -hsE '^\s*KillUserProcesses' /etc/systemd/logind.conf /etc/systemd/logind.conf.d/*.conf 2>/dev/null | tail -1 || true)
  if [[ "$kill" =~ [Yy]es ]]; then
    if loginctl enable-linger "$USER" 2>/dev/null; then ok "Włączono linger - procesy przeżyją wylogowanie"
    else warn "logind zabija procesy po wylogowaniu (KillUserProcesses=yes), a linger nie dał się włączyć - NIE wylogowuj się, tylko zablokuj ekran (Super+L)."; fi
  fi
  # usypianie: GNOME na zasilaniu sieciowym potrafi uśpić komputer po 15-20 min bezczynności
  if command -v gsettings >/dev/null && [[ -n "${DBUS_SESSION_BUS_ADDRESS:-}" ]]; then
    local t; t=$(gsettings get org.gnome.settings-daemon.plugins.power sleep-inactive-ac-type 2>/dev/null || true)
    if [[ "$t" == "'suspend'" || "$t" == "'hibernate'" ]]; then
      gsettings set org.gnome.settings-daemon.plugins.power sleep-inactive-ac-type 'nothing' 2>/dev/null \
        && ok "Wyłączono automatyczne usypianie (GNOME, zasilanie sieciowe) dla tego użytkownika" \
        || warn "Automatyczne usypianie jest włączone - wyłącz: Ustawienia -> Zasilanie -> Automatyczne wstrzymywanie"
    fi
  fi
}

launch() {   # $@ = argumenty run_plan.py; start w tle, niezależnie od terminala
  local p; p=$(running_pid)
  [[ -z "$p" ]] || die "Plan $PLAN już działa (PID $p). Podgląd: --log --plan $PLAN, zatrzymanie: --stop --plan $PLAN"
  local inhibit=()
  if command -v systemd-inhibit >/dev/null && systemd-inhibit --what=sleep:idle --who=kidney --why=test true 2>/dev/null; then
    inhibit=(systemd-inhibit --what=sleep:idle --who="kidney-stones" --why="nauka modeli" --mode=block)
  else
    warn "systemd-inhibit niedostępny w tej sesji - upewnij się, że komputer nie usypia się sam"
  fi
  {
    echo
    echo "===== $(date '+%F %T') start planu $PLAN: run_plan.py $*  (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-wszystkie})"
  } >> "$LOG"
  rm -f "$PIDF"                      # nowy PID zapisze sam proces nauki
  # setsid + nohup: proces (i cała jego grupa) odłączony od terminala - przeżywa jego zamknięcie
  setsid nohup /usr/bin/env bash "$REPO/scripts/run_linux.sh" --_worker -- "${inhibit[@]}" "$VPY" scripts/run_plan.py "$@" \
    >> "$LOG" 2>&1 < /dev/null &
  sleep 5
  local pid; pid=$(running_pid)
  [[ -n "$pid" ]] || { tail -n 30 "$LOG"; die "Plan nie wystartował - log powyżej ($LOG)"; }
  ok "Plan $PLAN działa w tle (PID $pid). Log: $LOG"
}

MODE="${1:-}"; shift || true

if [[ "$MODE" == "--_worker" ]]; then   # wewnętrzne: proces w tle uruchomiony przez launch()
  shift                                 # "--"
  exec 9> "$LOCK"
  flock -n 9 || die "Inna instancja planu już działa (blokada $LOCK)"
  echo "$$" > "$PIDF"                   # PID lidera grupy procesów (--status, --stop)
  set +e
  "$@"
  code=$?
  set -e
  echo "===== $(date '+%F %T') koniec planu: kod $code"
  if (( code == 0 )); then remove_autostart; fi   # plan skończony - autostart zbędny
  exit "$code"
fi

GPU=""; AUTOSTART=0; EXTRA=()
while (( $# )); do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --autostart) AUTOSTART=1; shift ;;
    --plan) shift 2 ;;   # odczytane na początku skryptu
    --) shift; EXTRA=("$@"); break ;;
    *) die "Nieznana opcja: $1 (argumenty run_plan.py podaj po --)" ;;
  esac
done
[[ -n "$GPU" ]] && export CUDA_VISIBLE_DEVICES="$GPU"
has_workers=0; for a in "${EXTRA[@]}"; do [[ "$a" == "--num-workers" ]] && has_workers=1; done
(( has_workers )) || EXTRA+=(--num-workers "$(default_workers)")
EXTRA=("${PLAN_ARGS[@]}" "${EXTRA[@]}")

case "$MODE" in
  --tests)    # tylko testy treningowe (reszta wymaga pełnego requirements.txt: nibabel, pydicom...)
    info "Testy treningowe (ok. 1-2 min, oczekiwane: 63 passed)"
    "$VPY" -m pytest -q tests/test_augmentations.py tests/test_build_combined.py tests/test_comet_logger.py \
      tests/test_data_datasets.py tests/test_data_preprocessing.py tests/test_models_and_metrics.py
    ;;
  --check)
    "$VPY" scripts/run_plan.py --check-data
    "$VPY" scripts/run_plan.py --dry-run "${EXTRA[@]}"
    ;;
  --test)
    if [[ "$PLAN" == 25d ]]; then   # 2.5D: epoka = wszystkie warstwy z kamieniem + 1,5x tyle zdrowych (bez skracania)
      info "Bieg próbny 2.5D: Barlicki, wariant C (najwięcej pamięci GPU), 1 pełna epoka, walidacja na 5 ROI + 9 ewaluacji (ok. 15 min)"
      TEST_DIR=runs/test_plan25d; TEST_RUN=barlicki_unet3plus25d_varC
      "$VPY" scripts/run_plan.py --out-dir "$TEST_DIR" --sources barlicki --variants C --comet-tags test \
        "${EXTRA[@]}" --train-args --epochs 1 --max-val-rois 5
    else
      info "Bieg próbny: Chinese, wariant A, 2 epoki po 20 próbek, walidacja na 5 ROI (ok. 10 min)"
      TEST_DIR=runs/test_plan; TEST_RUN=chinese_resunet3d_varA
      "$VPY" scripts/run_plan.py --out-dir "$TEST_DIR" --sources chinese --variants A --comet-tags test \
        "${EXTRA[@]}" --train-args --epochs 2 --samples-per-epoch 20 --max-val-rois 5
    fi
    echo
    f=$TEST_DIR/$TEST_RUN/comet_upload.json
    if [[ -f "$f" ]] && grep -q '"verified"' "$f"; then ok "Comet: modele zweryfikowane ($f)"
    else warn "Sprawdź $f (oczekiwane \"status\": \"verified\"; przy --no-comet pliku nie ma)"; fi
    ok "Wyniki próby: $TEST_DIR/plan_results.csv - jeśli wszystko OK: rm -rf $TEST_DIR"
    ;;
  --start)
    "$VPY" scripts/run_plan.py --check-data || die "Kontrola nie przeszła - plan NIE wystartował"
    session_checks
    printf '%s\n' "${CUDA_VISIBLE_DEVICES:-}" "${EXTRA[@]}" > "$ARGSF"
    (( AUTOSTART )) && install_autostart
    launch "${EXTRA[@]}"
    echo "Podgląd: bash scripts/run_linux.sh --log --plan $PLAN    Stan: --status --plan $PLAN    Comet: https://www.comet.com/jvsin/kidney-master-thesis"
    ;;
  --resume)   # wywoływane przez autostart (crontab @reboot)
    [[ -f "$ARGSF" ]] || die "Brak $ARGSF - nie ma czego wznawiać"
    mapfile -t saved < "$ARGSF"
    [[ -n "${saved[0]}" ]] && export CUDA_VISIBLE_DEVICES="${saved[0]}"
    for i in $(seq 1 10); do nvidia-smi >/dev/null 2>&1 && break; sleep 30; done
    launch "${saved[@]:1}"
    ;;
  --status)
    p=$(running_pid)
    if [[ -n "$p" ]]; then ok "Plan $PLAN działa (PID $p, od $(ps -o lstart= -p "$p"))"; else warn "Plan $PLAN nie działa"; fi
    crontab -l 2>/dev/null | grep -q "$CRON_TAG\$" && ok "Autostart po restarcie: włączony" || info "Autostart po restarcie: wyłączony"
    [[ -f "$LOG" ]] && { echo "--- ostatnie linie $LOG"; tail -n 15 "$LOG"; }
    echo "---"; nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv
    ;;
  --log)
    [[ -f "$LOG" ]] || die "Brak $LOG"
    tail -n 40 -f "$LOG"
    ;;
  --stop)
    p=$(running_pid)
    [[ -n "$p" ]] || { warn "Plan $PLAN nie działa"; exit 0; }
    kill -TERM -- "-$p" 2>/dev/null || kill -TERM "$p"
    for _ in $(seq 1 30); do kill -0 "$p" 2>/dev/null || break; sleep 1; done
    kill -0 "$p" 2>/dev/null && kill -KILL -- "-$p" 2>/dev/null || true
    echo "===== $(date '+%F %T') zatrzymano ręcznie (--stop)" >> "$LOG"
    ok "Zatrzymano plan $PLAN. Wznowienie (od last.pt): bash scripts/run_linux.sh --start --plan $PLAN"
    ;;
  --no-autostart) remove_autostart ;;
  *) sed -n '2,22p' "$0"; exit 1 ;;
esac
