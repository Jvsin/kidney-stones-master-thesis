#!/usr/bin/env bash
# Instalacja środowiska do nauki na Linuksie (Ubuntu): .venv + PyTorch z CUDA + requirements-train.txt.
# Instrukcja krok po kroku: docs/instalacja_linux.md
#
# Użycie (w katalogu repozytorium):
#   bash scripts/setup_linux.sh                 # instalacja / naprawa (można uruchamiać wielokrotnie)
#   TORCH_CUDA=cu128 bash scripts/setup_linux.sh   # wymuszenie konkretnego wariantu PyTorch
#   PYTHON=python3.12 bash scripts/setup_linux.sh  # wymuszenie interpretera
#
# Nie wymaga sudo. Jeśli systemowy Python jest za stary albo brak modułu venv, skrypt używa `uv`
# (instaluje go do ~/.local/bin i pobiera Pythona 3.12 do katalogu użytkownika).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
VENV="$REPO/.venv"
PY_MIN_MINOR=10                       # kod wymaga Pythona >= 3.10
CUDA_CANDIDATES=(cu132 cu130 cu128 cu126)   # od najnowszego; wybierane te, które obsługuje sterownik

ok()   { printf '\033[32m[OK ]\033[0m %s\n' "$*"; }
info() { printf '\033[36m[...]\033[0m %s\n' "$*"; }
warn() { printf '\033[33m[UWAGA]\033[0m %s\n' "$*"; }
die()  { printf '\033[31m[BŁĄD]\033[0m %s\n' "$*" >&2; exit 1; }

echo "=== Instalacja środowiska: $REPO"

# ---------------------------------------------------------------- 1. system i GPU
[[ -f /etc/os-release ]] && . /etc/os-release && ok "System: ${PRETTY_NAME:-?}"
command -v nvidia-smi >/dev/null || die "Brak nvidia-smi - brak sterownika NVIDIA. Poproś administratora o instalację sterownika (sudo ubuntu-drivers install)."
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader | sed 's/^/      GPU /'
DRIVER_CUDA="$(nvidia-smi | grep -oE 'CUDA Version: *[0-9]+\.[0-9]+' | grep -oE '[0-9]+\.[0-9]+' | head -1 || true)"
[[ -n "$DRIVER_CUDA" ]] || die "Nie udało się odczytać wersji CUDA sterownika z nvidia-smi."
ok "Sterownik obsługuje CUDA do $DRIVER_CUDA"
FREE_GB=$(df -Pk "$REPO" | awk 'NR==2 {printf "%d", $4/1024/1024}')
(( FREE_GB >= 25 )) && ok "Wolne miejsce: ${FREE_GB} GB" \
  || warn "Wolne miejsce: ${FREE_GB} GB - potrzeba ok. 7 GB na dane + 6 GB na .venv + ok. 5 GB na wyniki."

# ---------------------------------------------------------------- 2. Python
py_ok() { "$1" -c "import sys, venv, ensurepip; sys.exit(0 if sys.version_info >= (3, $PY_MIN_MINOR) else 1)" 2>/dev/null; }
PY="${PYTHON:-}"
if [[ -z "$PY" ]]; then
  for c in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null && py_ok "$c"; then PY="$c"; break; fi
  done
fi

if [[ -n "$PY" ]] && py_ok "$PY"; then
  ok "Python: $("$PY" --version) ($(command -v "$PY"))"
  if [[ ! -x "$VENV/bin/python" ]]; then
    info "Tworzę $VENV"
    "$PY" -m venv "$VENV"
  fi
else
  warn "Brak systemowego Pythona >= 3.$PY_MIN_MINOR z modułem venv - używam uv (bez sudo)."
  export PATH="$HOME/.local/bin:$PATH"
  if ! command -v uv >/dev/null; then
    command -v curl >/dev/null || die "Brak curl - zainstaluj Pythona: sudo apt install python3-venv python3-pip"
    info "Instaluję uv do ~/.local/bin"
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  if [[ ! -x "$VENV/bin/python" ]]; then
    info "Tworzę $VENV z Pythonem 3.12 (uv)"
    uv venv --seed --python 3.12 "$VENV"
  fi
fi

VPY="$VENV/bin/python"
[[ -x "$VPY" ]] || die "Nie powstało $VPY"
"$VPY" -c "import sys; sys.exit(0 if sys.version_info >= (3, $PY_MIN_MINOR) else 1)" \
  || die "W .venv jest za stary Python ($("$VPY" --version)). Usuń .venv (rm -rf .venv) i uruchom ponownie."
ok "venv: $("$VPY" --version)"
"$VPY" -m pip install --quiet --upgrade pip wheel

# ---------------------------------------------------------------- 3. PyTorch z CUDA
GPU_TEST='
import torch, sys
assert torch.cuda.is_available(), "torch.cuda.is_available() = False"
x = torch.randn(2, 1, 32, 32, 32, device="cuda")
w = torch.randn(4, 1, 3, 3, 3, device="cuda")
with torch.autocast("cuda", dtype=torch.float16):
    y = torch.nn.functional.conv3d(x, w)
torch.cuda.synchronize()
print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, GPU: {torch.cuda.get_device_name(0)}, "
      f"liczba GPU: {torch.cuda.device_count()}")
'
ver_le() { [[ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | head -1)" == "$1" ]]; }   # $1 <= $2

if "$VPY" -c "$GPU_TEST" 2>/dev/null; then
  ok "PyTorch z CUDA już działa - pomijam instalację torch"
else
  if [[ -n "${TORCH_CUDA:-}" ]]; then
    CANDS=("$TORCH_CUDA")
  else
    CANDS=()
    for c in "${CUDA_CANDIDATES[@]}"; do
      v="${c#cu}"; v="${v:0:${#v}-1}.${v: -1}"        # cu128 -> 12.8
      ver_le "$v" "$DRIVER_CUDA" && CANDS+=("$c")
    done
    (( ${#CANDS[@]} )) || die "Sterownik obsługuje tylko CUDA $DRIVER_CUDA - za stary dla PyTorch (potrzeba >= 12.6). Poproś o aktualizację sterownika NVIDIA."
  fi
  INSTALLED=""
  for c in "${CANDS[@]}"; do
    info "Instaluję PyTorch ($c) - pobieranie ok. 3 GB, kilka minut"
    if "$VPY" -m pip install --upgrade torch --index-url "https://download.pytorch.org/whl/$c"; then
      if "$VPY" -c "$GPU_TEST"; then INSTALLED="$c"; break; fi
      warn "torch ($c) zainstalowany, ale test GPU nie przeszedł - próbuję kolejnej wersji"
    else
      warn "Brak / błąd instalacji torch dla $c - próbuję kolejnej wersji"
    fi
  done
  [[ -n "$INSTALLED" ]] || die "Żaden wariant PyTorch nie działa z tym GPU/sterownikiem (próbowane: ${CANDS[*]})."
  ok "PyTorch zainstalowany ($INSTALLED)"
fi

# ---------------------------------------------------------------- 4. reszta zależności
info "Instaluję requirements-train.txt"
"$VPY" -m pip install --quiet -r requirements-train.txt
"$VPY" -c "$GPU_TEST" >/dev/null || die "Po instalacji requirements PyTorch przestał widzieć GPU (pip podmienił torch?)."
ok "Zależności: $("$VPY" -c 'import numpy, scipy, matplotlib, comet_ml; print(f"numpy {numpy.__version__}, scipy {scipy.__version__}, matplotlib {matplotlib.__version__}, comet_ml {comet_ml.__version__}")')"

# ---------------------------------------------------------------- 5. Comet i testy
if [[ ! -f .comet.config ]]; then
  cp comet.config.example .comet.config
  chmod 600 .comet.config
  warn "Utworzono .comet.config z szablonu - wklej klucz API w miejsce WKLEJ_TUTAJ_KLUCZ_API (nano .comet.config)"
elif grep -q WKLEJ_TUTAJ_KLUCZ_API .comet.config; then
  warn ".comet.config nadal zawiera WKLEJ_TUTAJ_KLUCZ_API - wklej klucz API (nano .comet.config)"
else
  chmod 600 .comet.config
  ok ".comet.config istnieje"
fi

# tylko testy treningowe: pozostałe (NIfTI/DICOM, przygotowanie danych) potrzebują pełnego requirements.txt
TRAIN_TESTS=(tests/test_augmentations.py tests/test_build_combined.py tests/test_comet_logger.py
             tests/test_data_datasets.py tests/test_data_preprocessing.py tests/test_models_and_metrics.py)
info "Testy treningowe (ok. 1-2 min, oczekiwane: 63 passed)"
if "$VPY" -m pytest -q "${TRAIN_TESTS[@]}" 2>&1 | tail -n 3; then :; fi

echo
ok "Gotowe. Dalej: docs/instalacja_linux.md, krok 5 (dane) i 6 (kontrola: bash scripts/run_linux.sh --check)."
