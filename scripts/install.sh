#!/usr/bin/env bash
# Qwen4-35B-A3B FITQ installer for TensorFold (Blackwell sm_120 and sm_121)
# Equal collaborators: Lasse (Maxrio9 / @lasse_ai) & Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# Upstream credit: ashhart/TensorFold (Apache-2.0), Qwen/Qwen4-35B-A3B, RadixArk/Qwen4-35B-A3B-Dflash2
#
# One command from nothing to a launchable setup:
#   1. checks the machine (GPU class, CUDA 13.x, Zig 0.17.0, git, Python 3.11+, disk space, Hugging Face CLI),
#   2. fetches TensorFold at the exact commit in ENGINE_PIN.json and builds it with the documented command,
#      or uses an existing binary (--engine-bin, with --allow-unpinned-engine), and builds the grammar library
#      libtfgrammar (structured output, forced tool calls) beside it from xgrammar at the engine's pinned tag,
#   3. downloads the preset's FITQ pack and the FITQ-6 DFlash2 drafter and checks their SHA-256 against
#      ENGINE_PIN.json. A pack that is not released on Hugging Face is reported as "not released",
#   4. installs the benchmark tool aktor-verify at the tested version (wheel SHA-256 checked) into the
#      repo's Python environment (.venv), which tools/verify.sh uses.
# It never uses sudo, never changes system settings and never deletes files.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
HELPER="$ROOT_DIR/tools/fitq_presets.py"

PIN_FILE="$ROOT_DIR/ENGINE_PIN.json"
PRESET="${FITQ_PRESET:-auto}"
ENGINE_DIR="${FITQ_ENGINE_DIR:-$ROOT_DIR/engine/TensorFold}"
WEIGHTS_DIR="${FITQ_WEIGHTS_DIR:-$ROOT_DIR/weights}"
MODEL_DIR="${FITQ_MODEL:-}"
TOOLCHAIN_DIR="${FITQ_TOOLCHAIN_DIR:-$ROOT_DIR/engine/toolchain}"
ENGINE_BIN="${FITQ_ENGINE_BIN:-}"
NVCC="${NVCC:-}"
ZIG="${ZIG:-}"
GPU_INDEX="${FITQ_GPU:-0}"
SKIP_ENGINE=0
SKIP_WEIGHTS=0
SKIP_AKTOR_VERIFY=0
VENV_DIR="${FITQ_VENV:-$ROOT_DIR/.venv}"
FETCH_ZIG=1
IGNORE_CARD_CHECK=0
ALLOW_UNPINNED_ENGINE=0
NO_GRAMMAR=0
XGRAMMAR_DIR="${FITQ_XGRAMMAR:-}"
DRY_RUN=0

# Zig 0.17.0 release tarballs (https://ziglang.org/download/index.json). Fetched into --toolchain-dir
# only when no zig 0.17.0 is found; no system install, no sudo.
ZIG_VERSION_PINNED="0.17.0"
ZIG_SHA256_X86_64="1cbe9df9f27e6b78d14ccbca43b6703a404ef79ef1c463de901d7f088d4e2026"
ZIG_SHA256_AARCH64="9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8"

# Free space the engine checkout plus its Zig cache and build output need (conservative estimate).
ENGINE_DISK_GIB=10

# Benchmark tool, pinned to the tested version. The wheel is checked against this SHA-256 before install.
AKTOR_VERIFY_VERSION="0.1.6"
AKTOR_VERIFY_WHEEL_NAME="aktor_verify-$AKTOR_VERIFY_VERSION-py3-none-any.whl"
AKTOR_VERIFY_WHEEL_SHA256="00d94e8486e941b87646420fd498b87aed4160a5ea0c1579d638c24ed5464f20"
AKTOR_VERIFY_WHEEL_URL="${AKTOR_VERIFY_WHEEL_URL:-https://github.com/aktor-lab/aktor-verify/releases/download/v$AKTOR_VERIFY_VERSION/$AKTOR_VERIFY_WHEEL_NAME}"
AKTOR_VERIFY_WHEEL_FILE=""

usage() {
  cat <<'EOF'
Usage: ./scripts/install.sh [options]

Builds TensorFold at the commit pinned in ENGINE_PIN.json and downloads the FITQ pack and FITQ-6 DFlash2
drafter for one preset, SHA-256 verified. Then prints the tools/start.sh command that serves it.

Presets (configs/presets/, only card classes with a real-hardware receipt in this repo):
  rtx-pro-6000          RTX PRO 6000 96 GB: 4.00 bpw + FITQ-6 drafter, auto (up to 256K) x 16 = 4.19M KV (default)
  rtx-pro-6000-quality  RTX PRO 6000 96 GB: 6.00 bpw + FITQ-6 drafter, auto (up to 256K) x 14 = 3.67M KV (max quality)
  dgx-spark             DGX Spark GB10: 4.00 bpw + FITQ-6 drafter, auto (up to 256K) x 16 = 4.19M KV (default on GB10)
  dgx-spark-quality     DGX Spark GB10: 6.00 bpw + FITQ-6 drafter, 16K x 8 (max quality on GB10)
  rtx-32gb              32 GB Blackwell: 4.00 bpw + FITQ-6 drafter, auto (up to 256K) x 1 (default on 32 GB)
  rtx-32gb-quality      32 GB Blackwell: 5.00 bpw + FITQ-6 drafter, auto (up to 256K) x 1 (max quality on 32 GB)
  rtx-16gb              16 GB Blackwell: 3.00 bpw + FITQ-6 drafter, 128K x 1 with expert offload (>= 32 GB RAM, default on 16 GB)
  rtx-16gb-quality      16 GB Blackwell: 4.00 bpw + FITQ-6 drafter, 128K x 1 with expert offload (>= 32 GB RAM)
  rtx-16gb-64k          16 GB Blackwell: 3.00 bpw + FITQ-6 drafter, 64K x 1 max-speed offload (>= 32 GB RAM)
  rtx-16gb-256k         16 GB Blackwell: 3.00 bpw + FITQ-6 drafter, 256K x 1 max-context offload (>= 32 GB RAM)
  rtx-16gb-no-offload   16 GB Blackwell: 3.00 bpw all-on-card, 16K x 1 --no-drafts (safe on 16 GB RAM hosts)
  auto                  detect the card with nvidia-smi and use its default preset (default)
Default serving and --bench via tools/start.sh enable TF_DFLASH2_SUFFIX=1 (exact KL=0.0; set TF_DFLASH2_SUFFIX=0 to opt out).
Only 24 GB cards have no preset yet; use the manual Quick start commands in README.md.

Options:
  --preset NAME        Preset name or auto (env FITQ_PRESET; default: auto)
  --list-presets       Show presets, pack status and pending card classes, then exit
  --engine-dir PATH    TensorFold checkout (env FITQ_ENGINE_DIR; default: ./engine/TensorFold)
  --weights-dir PATH   Where packs are stored, one folder per pack (env FITQ_WEIGHTS_DIR; default: ./weights)
  --model DIR          Target pack folder, for example your own copy of a pack that is not on Hugging Face
                       yet (env FITQ_MODEL; default: <weights-dir>/<preset pack>). It is checked against
                       the SHA-256 in ENGINE_PIN.json like a download
  --toolchain-dir PATH Where Zig 0.17.0 is unpacked if it is missing (env FITQ_TOOLCHAIN_DIR;
                       default: ./engine/toolchain)
  --engine-bin PATH    Use an existing tensorfold-native instead of building (env FITQ_ENGINE_BIN). Its
                       source commit cannot be checked here, so it needs --allow-unpinned-engine; check
                       the running server with tools/token_check.py or tools/verify.sh
  --allow-unpinned-engine
                       Accept an --engine-bin that this script did not build from the pinned commit
  --nvcc PATH          nvcc from CUDA 13.x (env NVCC; default: PATH, $CUDA_HOME/bin, /usr/local/cuda/bin)
  --zig PATH           zig 0.17.0 binary (env ZIG; default: PATH, then --toolchain-dir)
  --no-fetch-zig       Do not download Zig 0.17.0 when it is missing; fail with instructions instead
  --gpu N              GPU index to inspect (env FITQ_GPU; default: 0)
  --ignore-card-check  Allow a preset whose card class differs from the detected card
  --skip-engine        Do not build or verify the engine
  --no-grammar         Do not build libtfgrammar. Without it, structured output (response_format,
                       guided_*) and tool calls with tool_choice "required" or a named function are
                       refused with HTTP 400; plain chat works
  --xgrammar DIR       xgrammar checkout at the pinned tag to build libtfgrammar from (env FITQ_XGRAMMAR;
                       default: cloned into <toolchain-dir>/xgrammar-<tag>)
  --skip-weights       Do not download or verify packs
  --venv PATH          Python environment for the tools (env FITQ_VENV; default: ./.venv)
  --aktor-verify-wheel FILE
                       Install aktor-verify from this local wheel instead of downloading it
                       (its SHA-256 must still match the pin)
  --skip-aktor-verify  Do not install the benchmark tool aktor-verify
  --dry-run            Check and print every step without cloning, building or downloading.
                       Works without a GPU when --preset is given.
  -h, --help           Show this help text

Exit codes: 0 ready, 1 a requirement is missing or a check failed, 2 bad arguments,
            3 the preset needs a pack that is not released on Hugging Face, or the card has no preset yet.
EOF
}

die() { echo "Error: $*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset)          PRESET="${2:?missing value for --preset}"; shift 2 ;;
    --list-presets)    python3 "$HELPER" --pin "$PIN_FILE" list; exit 0 ;;
    --engine-dir)      ENGINE_DIR="${2:?missing value for --engine-dir}"; shift 2 ;;
    --weights-dir)     WEIGHTS_DIR="${2:?missing value for --weights-dir}"; shift 2 ;;
    --model)           MODEL_DIR="${2:?missing value for --model}"; shift 2 ;;
    --toolchain-dir)   TOOLCHAIN_DIR="${2:?missing value for --toolchain-dir}"; shift 2 ;;
    --engine-bin)      ENGINE_BIN="${2:?missing value for --engine-bin}"; shift 2 ;;
    --allow-unpinned-engine) ALLOW_UNPINNED_ENGINE=1; shift ;;
    --nvcc)            NVCC="${2:?missing value for --nvcc}"; shift 2 ;;
    --zig)             ZIG="${2:?missing value for --zig}"; shift 2 ;;
    --no-fetch-zig)    FETCH_ZIG=0; shift ;;
    --gpu)             GPU_INDEX="${2:?missing value for --gpu}"; shift 2 ;;
    --ignore-card-check) IGNORE_CARD_CHECK=1; shift ;;
    --skip-engine)     SKIP_ENGINE=1; shift ;;
    --no-grammar)      NO_GRAMMAR=1; shift ;;
    --xgrammar)        XGRAMMAR_DIR="${2:?missing value for --xgrammar}"; shift 2 ;;
    --skip-weights)    SKIP_WEIGHTS=1; shift ;;
    --venv)            VENV_DIR="${2:?missing value for --venv}"; shift 2 ;;
    --aktor-verify-wheel) AKTOR_VERIFY_WHEEL_FILE="${2:?missing value for --aktor-verify-wheel}"; shift 2 ;;
    --skip-aktor-verify) SKIP_AKTOR_VERIFY=1; shift ;;
    --dry-run)         DRY_RUN=1; shift ;;
    -h|--help)         usage; exit 0 ;;
    *)                 echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -f "$PIN_FILE" ]] || die "ENGINE_PIN.json not found at $PIN_FILE"
command -v python3 >/dev/null 2>&1 || die "python3 (3.11 or newer) is required. Install it with your package manager."
python3 "$HELPER" --pin "$PIN_FILE" list >/dev/null || die "cannot read the presets (see the message above)."

say() { echo "[install] $*"; }
run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[dry-run]'; printf ' %q' "$@"; printf '\n'
  else
    "$@"
  fi
}

PROBLEMS=()
problem() { PROBLEMS+=("$*"); }

# ---------------------------------------------------------------- machine and card
HOST_OS="$(uname -s)"
HOST_ARCH="$(uname -m)"
[[ "$HOST_ARCH" == "arm64" ]] && HOST_ARCH="aarch64"

GPU_NAME=""
GPU_CAP=""
GPU_VRAM_MIB=""
GPU_DRIVER=""
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_LINE="$(nvidia-smi -i "$GPU_INDEX" --query-gpu=name,compute_cap,memory.total,driver_version \
              --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)"
  if [[ -n "$GPU_LINE" ]]; then
    IFS=',' read -r GPU_NAME GPU_CAP GPU_VRAM_MIB GPU_DRIVER <<<"$GPU_LINE"
    GPU_NAME="$(echo "$GPU_NAME" | sed 's/^ *//; s/ *$//')"
    GPU_CAP="$(echo "$GPU_CAP" | tr -d ' ')"
    GPU_VRAM_MIB="$(echo "$GPU_VRAM_MIB" | tr -dc '0-9')"
    GPU_DRIVER="$(echo "$GPU_DRIVER" | tr -d ' ')"
  fi
fi

DETECT_CLASS=""; DETECT_STATUS=""; DETECT_PRESET=""; DETECT_LABEL=""; DETECT_NOTE=""
if [[ -n "$GPU_CAP" ]]; then
  eval "$(python3 "$HELPER" --pin "$PIN_FILE" detect --compute-cap "$GPU_CAP" ${GPU_VRAM_MIB:+--vram-mib "$GPU_VRAM_MIB"})"
  GPU_MEM_TEXT="unified memory"  # GB10 reports [N/A] for memory.total
  [[ -z "$GPU_VRAM_MIB" ]] || GPU_MEM_TEXT="$GPU_VRAM_MIB MiB"
  say "GPU $GPU_INDEX:     $GPU_NAME (compute capability $GPU_CAP, $GPU_MEM_TEXT, driver $GPU_DRIVER)"
  say "Card class: ${DETECT_LABEL:-unknown} (${DETECT_STATUS})"
fi

if [[ "$PRESET" == "auto" ]]; then
  if [[ -z "$GPU_CAP" ]]; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      die "no NVIDIA GPU visible (nvidia-smi). For a dry run without a GPU pass --preset <name> (see --list-presets)."
    fi
    die "no NVIDIA GPU visible: nvidia-smi is missing or shows no GPU $GPU_INDEX. Install the NVIDIA driver first, or pass --preset <name>."
  fi
  case "$DETECT_STATUS" in
    covered) PRESET="$DETECT_PRESET" ;;
    pending)
      echo "[install] This card is a ${DETECT_LABEL}. There is no preset for it yet." >&2
      echo "[install] ${DETECT_NOTE}" >&2
      echo "[install] Covered today: RTX PRO 6000 96 GB, DGX Spark (GB10), 32 GB Blackwell, and 16 GB Blackwell. See ./scripts/install.sh --list-presets." >&2
      exit 3 ;;
    *)
      echo "[install] Unsupported GPU: ${DETECT_NOTE}." >&2
      exit 3 ;;
  esac
fi

RESOLVED="$(python3 "$HELPER" --pin "$PIN_FILE" resolve "$PRESET" --arch "$HOST_ARCH")" || exit 2
eval "$RESOLVED"

if [[ -n "$DETECT_CLASS" && "$DETECT_CLASS" != "$PRESET_CLASS" ]]; then
  if [[ "$IGNORE_CARD_CHECK" -eq 1 ]]; then
    say "WARNING: preset $PRESET_NAME is for card class $PRESET_CLASS, this card is $DETECT_CLASS (--ignore-card-check)."
  else
    die "preset $PRESET_NAME is for card class $PRESET_CLASS, but GPU $GPU_INDEX is a ${DETECT_LABEL}. Pick the matching preset, or pass --ignore-card-check."
  fi
fi

cat <<EOF
[install] Preset:     $PRESET_NAME ($PRESET_TITLE)
[install] Engine:     $ENGINE_REPO @ $ENGINE_COMMIT (branch $ENGINE_BRANCH), sm_$PRESET_SM
[install] Pack:       $PACK_REPO ($PACK_STATUS)
[install] Drafter:    ${DRAFTER_REPO:-off} ${DRAFTER_STATUS:+($DRAFTER_STATUS)}
[install] Engine dir: $ENGINE_DIR
[install] Weights:    $WEIGHTS_DIR
[install] Pack dir:   ${MODEL_DIR:-$WEIGHTS_DIR/$PACK_NAME}
EOF
XGRAMMAR_DIR="${XGRAMMAR_DIR:-$TOOLCHAIN_DIR/xgrammar-$XGRAMMAR_TAG}"
[[ "$XGRAMMAR_DIR" == /* ]] || XGRAMMAR_DIR="$PWD/$XGRAMMAR_DIR"
if [[ "$SKIP_ENGINE" -eq 1 ]]; then
  :
elif [[ "$NO_GRAMMAR" -eq 1 ]]; then
  say "Grammar:    skipped (--no-grammar): structured output and required tool calls will return HTTP 400"
elif [[ -z "$ENGINE_BIN" ]]; then
  say "Grammar:    $GRAMMAR_LIB from xgrammar $XGRAMMAR_TAG, built beside the engine"
fi

# ---------------------------------------------------------------- helpers
file_size_bytes() { stat -L -c %s -- "$1" 2>/dev/null || stat -L -f %z -- "$1" 2>/dev/null || echo ""; }

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum -- "$1" | awk '{print $1}'
  else shasum -a 256 -- "$1" | awk '{print $1}'; fi
}

# SHA-256 cached by realpath + size + mtime, so a re-run does not re-read 40 GB.
cached_sha256() {
  local file="$1" cache="$WEIGHTS_DIR/.fitq-sha256-cache" real size mtime key hit actual
  real="$(cd -- "$(dirname -- "$file")" && pwd)/$(basename -- "$file")"
  size="$(file_size_bytes "$file")"
  mtime="$(stat -L -c %Y -- "$file" 2>/dev/null || stat -L -f %m -- "$file" 2>/dev/null || echo 0)"
  key="$real|$size|$mtime"
  if [[ -f "$cache" ]]; then
    hit="$(awk -F'\t' -v k="$key" '$1 == k { print $2 }' "$cache" | tail -n 1)"
    if [[ -n "$hit" ]]; then echo "$hit"; return 0; fi
  fi
  actual="$(sha256_of "$file")"
  printf '%s\t%s\n' "$key" "$actual" >>"$cache" 2>/dev/null || true
  echo "$actual"
}

# Free space in GiB at PATH, or at its nearest existing parent.
free_gib() {
  local p="$1"
  while [[ ! -e "$p" && "$p" != "/" && "$p" != "." ]]; do p="$(dirname -- "$p")"; done
  df -Pk -- "$p" 2>/dev/null | awk 'NR==2 { printf "%d", $4 / 1048576 }'
}

# curl with three tries and backoff (2 s, 4 s) on connection errors (HTTP 000), 429 and 5xx.
# Sets HTTP_CODE and, when curl itself failed, HTTP_ERR with curl's own error line.
HTTP_CODE=""
HTTP_ERR=""
http_get() { # url output-file [extra curl args...]
  local url="$1" out="$2" try errfile
  shift 2
  errfile="$(mktemp)"
  for try in 1 2 3; do
    HTTP_CODE="$(curl -sS -L -o "$out" -w '%{http_code}' "$@" "$url" 2>"$errfile")" || true
    HTTP_ERR="$(tr '\n' ' ' <"$errfile" | sed 's/ *$//')"
    case "$HTTP_CODE" in
      000|429|5??) ;;
      *) break ;;
    esac
    if [[ "$try" -lt 3 ]]; then
      echo "[install] $url: ${HTTP_ERR:-HTTP $HTTP_CODE}; retrying in $((2 ** try)) s (attempt $try of 3)" >&2
      sleep $((2 ** try))
    fi
  done
  rm -f "$errfile"
}

# Hugging Face model API: sets HTTP_CODE/HTTP_ERR, writes the JSON listing to the given file.
hf_api() { # repo output-file
  http_get "https://huggingface.co/api/models/$1" "$2" --max-time 30
}

# Plain sentence for a failed Hugging Face request.
hf_error_text() { # repo
  if [[ "$HTTP_CODE" == "000" || -z "$HTTP_CODE" ]]; then
    echo "Could not reach Hugging Face for $1 after 3 tries: ${HTTP_ERR:-no answer}."
  else
    echo "Hugging Face answered HTTP $HTTP_CODE for $1${HTTP_ERR:+ ($HTTP_ERR)}."
  fi
}

# Version of aktor-verify in the tools environment, or nothing.
aktor_verify_installed() {
  [[ -x "$VENV_DIR/bin/python" ]] || return 0
  "$VENV_DIR/bin/python" -c 'import importlib.metadata as m; print(m.version("aktor-verify"))' 2>/dev/null || true
}

zig_version_of() { "$1" version 2>/dev/null | head -n 1 | tr -d ' ' || true; }

nvcc_release_of() { "$1" --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1; }

# ---------------------------------------------------------------- requirement checks
if [[ "$HOST_OS" != "Linux" && "$DRY_RUN" -eq 0 && "$SKIP_ENGINE" -eq 0 && -z "$ENGINE_BIN" ]]; then
  problem "TensorFold's CUDA build runs on Linux only; this machine runs $HOST_OS."
fi
case "$PRESET_SM:$HOST_ARCH" in
  121:aarch64|120:x86_64) ;;
  *) [[ "$DRY_RUN" -eq 1 ]] || say "WARNING: sm_$PRESET_SM on a $HOST_ARCH host is not a combination this repo has receipts for." ;;
esac
if [[ -z "$GPU_CAP" && "$DRY_RUN" -eq 0 && "$SKIP_ENGINE" -eq 0 ]]; then
  problem "No NVIDIA GPU visible to nvidia-smi (GPU $GPU_INDEX). Install the NVIDIA driver for your Blackwell card."
fi
command -v sha256sum >/dev/null 2>&1 || command -v shasum >/dev/null 2>&1 || problem "sha256sum (coreutils) is missing."
command -v curl >/dev/null 2>&1 || problem "curl is missing (needed to reach Hugging Face and to fetch Zig)."

# ENGINE_BIN is set to the built binary later; remember whether the user gave one.
ENGINE_BIN_GIVEN=0
if [[ -n "$ENGINE_BIN" ]]; then ENGINE_BIN_GIVEN=1; fi
if [[ "$SKIP_ENGINE" -eq 0 ]]; then
  if [[ -n "$ENGINE_BIN" ]]; then
    [[ -x "$ENGINE_BIN" || "$DRY_RUN" -eq 1 ]] || problem "--engine-bin $ENGINE_BIN is not an executable file."
    if [[ "$ALLOW_UNPINNED_ENGINE" -ne 1 ]]; then
      problem "--engine-bin $ENGINE_BIN: this script cannot tell which commit a binary it did not build comes from (builds are not byte-reproducible, so the SHA-256 values in ENGINE_PIN.json identify the release gate binaries only, not yours). Drop --engine-bin to build the pinned commit here, or add --allow-unpinned-engine and check the running server with tools/token_check.py or tools/verify.sh."
    fi
  else
    command -v git >/dev/null 2>&1 || problem "git is missing (needed to fetch TensorFold)."
    if [[ "$NO_GRAMMAR" -eq 0 && -e "$XGRAMMAR_DIR" && ! -d "$XGRAMMAR_DIR/.git" && ! -f "$XGRAMMAR_DIR/.git" ]]; then
      problem "$XGRAMMAR_DIR exists and is not a git checkout of xgrammar. Pass another --xgrammar, or --no-grammar."
    fi
    # CUDA 13.x nvcc. Without --nvcc: $CUDA_HOME, /usr/local/cuda and /usr/local/cuda-13* come before PATH,
    # because distribution packages often put an older nvcc in /usr/bin.
    if [[ -n "$NVCC" ]]; then
      if [[ ! -x "$NVCC" ]]; then
        problem "--nvcc $NVCC is not an executable file."
      else
        NVCC_REL="$(nvcc_release_of "$NVCC")"
        if [[ "${NVCC_REL%%.*}" != "13" ]]; then
          problem "--nvcc $NVCC reports CUDA ${NVCC_REL:-unknown}; TensorFold $ENGINE_COMMIT needs CUDA ${ENGINE_CUDA}. Pass --nvcc with the nvcc of a CUDA 13 toolkit (for example /usr/local/cuda-13.0/bin/nvcc)."
        else
          say "nvcc:       $NVCC (CUDA $NVCC_REL)"
        fi
      fi
    else
      NVCC_SEEN=()
      for cand in "${CUDA_HOME:+$CUDA_HOME/bin/nvcc}" /usr/local/cuda/bin/nvcc /usr/local/cuda-13*/bin/nvcc \
                  "$(command -v nvcc 2>/dev/null || true)"; do
        [[ -n "$cand" && -x "$cand" ]] || continue
        rel="$(nvcc_release_of "$cand")"
        if [[ "${rel%%.*}" == "13" ]]; then NVCC="$cand"; NVCC_REL="$rel"; break; fi
        NVCC_SEEN+=("$cand (CUDA ${rel:-unknown})")
      done
      if [[ -n "$NVCC" ]]; then
        say "nvcc:       $NVCC (CUDA $NVCC_REL)"
      elif [[ ${#NVCC_SEEN[@]} -gt 0 ]]; then
        problem "No CUDA 13 nvcc found; only ${NVCC_SEEN[*]}. TensorFold $ENGINE_COMMIT needs CUDA ${ENGINE_CUDA}. Install the CUDA 13 toolkit (it needs administrator rights, so this script does not do it), or pass --nvcc with the nvcc of a CUDA 13 toolkit (for example /usr/local/cuda-13.0/bin/nvcc)."
      else
        problem "CUDA 13.x is missing: no nvcc in \$CUDA_HOME/bin, /usr/local/cuda/bin, /usr/local/cuda-13*/bin or on PATH. Install the CUDA 13 toolkit (it needs administrator rights, so this script does not do it), or pass --nvcc <path>."
      fi
    fi
    # Zig 0.17.0
    ZIG_FROM_TOOLCHAIN="$TOOLCHAIN_DIR/zig-$HOST_ARCH-linux-$ZIG_VERSION_PINNED/zig"
    if [[ -z "$ZIG" ]]; then
      for cand in "$(command -v zig 2>/dev/null || true)" "$ZIG_FROM_TOOLCHAIN"; do
        if [[ -n "$cand" && -x "$cand" && "$(zig_version_of "$cand")" == "$ZIG_VERSION_PINNED" ]]; then ZIG="$cand"; break; fi
      done
    fi
    if [[ -n "$ZIG" ]]; then
      ZV="$(zig_version_of "$ZIG")"
      if [[ "$ZV" != "$ZIG_VERSION_PINNED" ]]; then
        problem "zig at $ZIG is version ${ZV:-unknown}; TensorFold $ENGINE_COMMIT builds with Zig $ZIG_VERSION_PINNED."
      else
        say "zig:        $ZIG ($ZV)"
      fi
    elif [[ "$FETCH_ZIG" -eq 1 ]]; then
      case "$HOST_ARCH" in
        x86_64|aarch64) say "zig:        Zig $ZIG_VERSION_PINNED not found; it will be fetched into $TOOLCHAIN_DIR (no sudo)."
                        command -v tar >/dev/null 2>&1 || problem "tar is missing (needed to unpack Zig)."
                        command -v xz >/dev/null 2>&1 || problem "xz is missing (needed to unpack Zig). Install xz-utils, or install Zig $ZIG_VERSION_PINNED yourself and pass --zig <path>." ;;
        *) problem "Zig $ZIG_VERSION_PINNED is missing and no tarball is known for $HOST_ARCH. Pass --zig <path>." ;;
      esac
    else
      problem "Zig $ZIG_VERSION_PINNED is missing. Download it from https://ziglang.org/download/ and pass --zig <path>, or drop --no-fetch-zig."
    fi
    FREE="$(free_gib "$ENGINE_DIR")"
    if [[ ! -x "$ENGINE_DIR/out/native/bin/tensorfold-native" && -n "$FREE" && "$FREE" -lt "$ENGINE_DISK_GIB" ]]; then
      problem "Only ${FREE} GiB free for the engine build at $ENGINE_DIR; allow about ${ENGINE_DISK_GIB} GiB."
    fi
  fi
fi

# Packs: which ones must be downloaded, are they on Hugging Face, and is there room?
PACK_DIR="${MODEL_DIR:-$WEIGHTS_DIR/$PACK_NAME}"
[[ "$PACK_DIR" == "/" ]] || PACK_DIR="${PACK_DIR%/}"
DRAFTER_DIR=""
[[ "$DRAFTER_NAME" != "off" ]] && DRAFTER_DIR="$WEIGHTS_DIR/$DRAFTER_NAME"
NEED_BYTES=0
DOWNLOADS=()
PENDING=()
HF_LISTING_DIR="$(mktemp -d)"
trap 'rm -rf -- "$HF_LISTING_DIR"' EXIT
check_pack() { # name repo file bytes status dir
  local name="$1" repo="$2" file="$3" bytes="$4" status="$5" dir="$6" have
  if [[ -f "$dir/$file" ]]; then
    have="$(file_size_bytes "$dir/$file")"
    if [[ "$have" != "$bytes" ]]; then
      problem "$dir/$file is $have bytes, but the pinned $name is $bytes bytes. Move the incomplete or foreign file away and re-run."
    fi
    return 0
  fi
  hf_api "$repo" "$HF_LISTING_DIR/$name.json"
  if [[ "$HTTP_CODE" == "200" ]]; then
    DOWNLOADS+=("$name")
    NEED_BYTES=$((NEED_BYTES + bytes))
  elif [[ "$status" == "not-released" && "$HTTP_CODE" != "000" ]]; then
    PENDING+=("$name")
  else
    problem "$(hf_error_text "$repo") Check the network and https://huggingface.co/$repo, then re-run."
  fi
}

# Source files: the pack's FITQ header lists them in meta.source_files with size and SHA-256, and
# TensorFold refuses to load the folder unless every listed file is present and matches. The list is read
# from the header itself (the local file, or the header bytes of the Hugging Face file), never hard-coded.
# A listed file that the public repo does not ship is skipped: the pinned engine loads a pack without its
# optional statistics file, which is the one listed file the public 4.00 bpw repo leaves out. (The engine
# before the pin, dd2cfe0a, refused such a folder; this installer no longer stops for it, since the pin
# cannot point there.)
SOURCE_LINES=()   # name<TAB>bytes<TAB>sha256 of every listed file that goes into the pack folder
SOURCE_FETCH=()   # names to download with the pack
SOURCE_ABSENT=()  # listed, not on disk, not in the public repo
pack_sources() { # name repo file dir
  local name="$1" repo="$2" file="$3" dir="$4" hdr listing len out n b s on
  hdr="$dir/$file"
  listing="$HF_LISTING_DIR/$name.json"
  local extra=() unknown=()
  if [[ ! -f "$hdr" ]]; then
    [[ -s "$listing" ]] || return 0   # pending or unreachable: reported above
    hdr="$HF_LISTING_DIR/$name.header"
    http_get "https://huggingface.co/$repo/resolve/main/$file" "$hdr" -r 0-15 --max-filesize 1048576 --max-time 60
    [[ "$HTTP_CODE" == "206" || "$HTTP_CODE" == "200" ]] || { problem "Could not read the header of $repo/$file. $(hf_error_text "$repo")"; return 0; }
    len="$(python3 "$HELPER" --pin "$PIN_FILE" header-length "$hdr")" || { problem "$repo/$file does not start with a FITQ header."; return 0; }
    http_get "https://huggingface.co/$repo/resolve/main/$file" "$hdr" -r "0-$((len + 15))" \
      --max-filesize $((len + 16 + 1048576)) --max-time 600
    [[ "$HTTP_CODE" == "206" || "$HTTP_CODE" == "200" ]] || { problem "Could not read the header of $repo/$file. $(hf_error_text "$repo")"; return 0; }
  fi
  if [[ ! -s "$listing" ]]; then
    hf_api "$repo" "$listing"
    [[ "$HTTP_CODE" == "200" ]] || : >"$listing"
  fi
  [[ -s "$listing" ]] && extra=(--hf-listing "$listing")
  out="$(python3 "$HELPER" --pin "$PIN_FILE" sources "$hdr" ${extra[@]+"${extra[@]}"})" \
    || { problem "Could not read the source file list from the header of $hdr."; return 0; }
  while IFS=$'\t' read -r n b s on; do
    [[ -n "$n" ]] || continue
    if [[ -f "$dir/$n" ]]; then
      SOURCE_LINES+=("$n"$'\t'"$b"$'\t'"$s")
    elif [[ "$on" == "1" ]]; then
      SOURCE_LINES+=("$n"$'\t'"$b"$'\t'"$s")
      SOURCE_FETCH+=("$n")
    elif [[ "$on" == "0" ]]; then
      SOURCE_ABSENT+=("$n")
    else
      unknown+=("$n")
    fi
  done <<<"$out"
  if [[ ${#unknown[@]} -gt 0 ]]; then
    problem "$dir is missing ${unknown[*]}, which the header of $file lists as source files, and $repo cannot be listed on Hugging Face to fetch them. Copy them into $dir (sizes and SHA-256 must match the header) and re-run."
  fi
}

if [[ "$SKIP_WEIGHTS" -eq 0 ]]; then
  check_pack "$PACK_NAME" "$PACK_REPO" "$PACK_FILE" "$PACK_BYTES" "$PACK_STATUS" "$PACK_DIR"
  if [[ -n "$DRAFTER_DIR" ]]; then
    check_pack "$DRAFTER_NAME" "$DRAFTER_REPO" "$DRAFTER_FILE" "$DRAFTER_BYTES" "$DRAFTER_STATUS" "$DRAFTER_DIR"
  fi
  pack_sources "$PACK_NAME" "$PACK_REPO" "$PACK_FILE" "$PACK_DIR"
  if [[ ${#SOURCE_ABSENT[@]} -gt 0 ]]; then
    say "Source files: the header also lists ${SOURCE_ABSENT[*]}, which $PACK_REPO does not ship; skipped, TensorFold ${ENGINE_COMMIT:0:8} loads the pack without it."
  fi
  if [[ ${#SOURCE_FETCH[@]} -gt 0 ]]; then
    say "Source files: the pack header also lists ${SOURCE_FETCH[*]}; they are downloaded with the pack."
  fi
  if [[ ${#DOWNLOADS[@]} -gt 0 || ${#SOURCE_FETCH[@]} -gt 0 ]]; then
    HF_CLI="$(command -v hf || command -v huggingface-cli || true)"
    if [[ -z "$HF_CLI" && -x "$VENV_DIR/bin/hf" ]]; then HF_CLI="$VENV_DIR/bin/hf"; fi
    if [[ -z "$HF_CLI" ]]; then
      say "hf:         Hugging Face CLI not found; it will be installed into $VENV_DIR (no sudo)."
      NEED_VENV=1
      INSTALL_HF_CLI=1
    fi
    NEED_GIB=$(( (NEED_BYTES + 1073741823) / 1073741824 + 2 ))
    FREE="$(free_gib "$WEIGHTS_DIR")"
    if [[ -n "$FREE" && "$FREE" -lt "$NEED_GIB" ]]; then
      problem "Only ${FREE} GiB free at $WEIGHTS_DIR; the download needs about ${NEED_GIB} GiB ($(IFS=,; echo "${DOWNLOADS[*]}"))."
    fi
  fi
fi

# Benchmark tool aktor-verify (pinned wheel) and the Python environment it lives in.
if [[ "$SKIP_AKTOR_VERIFY" -eq 0 ]]; then
  NEED_VENV=1
  if [[ -n "$AKTOR_VERIFY_WHEEL_FILE" ]]; then
    [[ -f "$AKTOR_VERIFY_WHEEL_FILE" ]] || problem "--aktor-verify-wheel $AKTOR_VERIFY_WHEEL_FILE does not exist."
  elif [[ "$(aktor_verify_installed)" != "$AKTOR_VERIFY_VERSION" ]]; then
    http_get "$AKTOR_VERIFY_WHEEL_URL" /dev/null -I --max-time 30
    if [[ "$HTTP_CODE" != "200" ]]; then
      problem "aktor-verify $AKTOR_VERIFY_VERSION, the tested version of the benchmark tool, could not be downloaded ($AKTOR_VERIFY_WHEEL_URL: ${HTTP_ERR:-HTTP $HTTP_CODE}). Check the network and re-run, pass --aktor-verify-wheel <file> with that wheel, or pass --skip-aktor-verify to install without the benchmark tool."
    fi
  fi
fi
if [[ "${NEED_VENV:-0}" -eq 1 && ! -x "$VENV_DIR/bin/python" ]]; then
  if ! python3 -c 'import venv, ensurepip' >/dev/null 2>&1; then
    problem "python3 cannot create a virtual environment here (the venv/ensurepip module is missing). On Ubuntu or Debian install the python3-venv package with your administrator (this script never runs sudo), then re-run."
  fi
fi

if [[ ${#PENDING[@]} -gt 0 ]]; then
  for p in "${PENDING[@]}"; do
    echo "[install] $p is not released on Hugging Face. Preset $PRESET_NAME cannot be installed from Hugging Face today." >&2
  done
  echo "[install] Use a released preset (see ./scripts/install.sh --list-presets), or pass --model <folder> with your own copy of the pack (or place it in $WEIGHTS_DIR/<pack name>/) and re-run; its SHA-256 must match ENGINE_PIN.json." >&2
  exit 3
fi

if [[ ${#PROBLEMS[@]} -gt 0 ]]; then
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] A real run would stop here. Missing on this machine:" >&2
    for p in "${PROBLEMS[@]}"; do echo "  - $p" >&2; done
  else
    echo "[install] Cannot continue. Fix these first:" >&2
    for p in "${PROBLEMS[@]}"; do echo "  - $p" >&2; done
    exit 1
  fi
fi

# ---------------------------------------------------------------- Python environment and aktor-verify
ensure_venv() {
  if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    say "Creating the tools environment $VENV_DIR"
    run_cmd python3 -m venv "$VENV_DIR"
  fi
}
if [[ "${NEED_VENV:-0}" -eq 1 ]]; then
  ensure_venv
fi
if [[ "${INSTALL_HF_CLI:-0}" -eq 1 ]]; then
  say "Installing the Hugging Face CLI into $VENV_DIR"
  run_cmd "$VENV_DIR/bin/pip" install --disable-pip-version-check -q "huggingface_hub[cli]"
  HF_CLI="$VENV_DIR/bin/hf"
fi
if [[ "$SKIP_AKTOR_VERIFY" -eq 1 ]]; then
  say "Skipping the benchmark tool (--skip-aktor-verify)."
elif [[ "$(aktor_verify_installed)" == "$AKTOR_VERIFY_VERSION" && -z "$AKTOR_VERIFY_WHEEL_FILE" ]]; then
  say "aktor-verify $AKTOR_VERIFY_VERSION already installed in $VENV_DIR"
else
  WHEEL="$AKTOR_VERIFY_WHEEL_FILE"
  if [[ -z "$WHEEL" ]]; then
    WHEEL="$VENV_DIR/wheels/$AKTOR_VERIFY_WHEEL_NAME"
    say "Downloading aktor-verify $AKTOR_VERIFY_VERSION from $AKTOR_VERIFY_WHEEL_URL"
    run_cmd mkdir -p "$VENV_DIR/wheels"
    run_cmd curl -fL --retry 3 -o "$WHEEL" "$AKTOR_VERIFY_WHEEL_URL"
  fi
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] sha256($WHEEL) == $AKTOR_VERIFY_WHEEL_SHA256"
  else
    AV_SHA="$(sha256_of "$WHEEL")"
    [[ "$AV_SHA" == "$AKTOR_VERIFY_WHEEL_SHA256" ]] || die "aktor-verify wheel $WHEEL has SHA-256 $AV_SHA, but the tested $AKTOR_VERIFY_VERSION wheel is $AKTOR_VERIFY_WHEEL_SHA256. Not installing it."
    say "aktor-verify wheel SHA-256 OK: $AV_SHA"
  fi
  # pip needs a file name that follows the wheel naming rules, so a local wheel is passed as is.
  run_cmd "$VENV_DIR/bin/pip" install --disable-pip-version-check -q --force-reinstall "$WHEEL"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    [[ "$(aktor_verify_installed)" == "$AKTOR_VERIFY_VERSION" ]] || die "aktor-verify did not install as version $AKTOR_VERIFY_VERSION into $VENV_DIR."
    say "aktor-verify $AKTOR_VERIFY_VERSION installed in $VENV_DIR"
  fi
fi

# ---------------------------------------------------------------- engine
STAMP_NAME=".fitq-engine-stamp"
GRAMMAR_STATE=""   # built, present, missing or skipped; empty with --skip-engine

# libtfgrammar as TensorFold finds it: the server's ../lib (where `zig build grammar` installs it), else its
# own folder. Prints the path, or nothing.
grammar_lib_of() { # engine binary
  local d
  d="$(dirname -- "$1")"
  if [[ -f "$d/../lib/$GRAMMAR_LIB" ]]; then echo "$(cd -- "$d/../lib" && pwd)/$GRAMMAR_LIB"
  elif [[ -f "$d/$GRAMMAR_LIB" ]]; then echo "$d/$GRAMMAR_LIB"; fi
}

grammar_fail() { # what failed
  die "$1 (error above). $GRAMMAR_LIB is what structured output and tool calls with tool_choice \"required\" or a named function need. Fix the error and re-run, or pass --no-grammar to install without them (those requests then return HTTP 400)."
}

# The engine's own build step (zig/build/grammar.zig): `zig build grammar -Dxgrammar=DIR` compiles xgrammar's
# C++ sources and TensorFold's shim with Zig's clang and libc++, so it needs nothing beyond git and Zig. It
# accepts only a git checkout whose exact tag is the one the engine pins, cloned with its submodules.
build_grammar() {
  local xg="$XGRAMMAR_DIR" head lib
  if [[ -d "$xg/.git" || -f "$xg/.git" ]]; then
    say "Using the xgrammar checkout $xg"
    if [[ "$DRY_RUN" -eq 0 && -n "$(git -C "$xg" status --porcelain --untracked-files=no 2>/dev/null)" ]]; then
      die "$xg has local changes. Use a clean xgrammar $XGRAMMAR_TAG checkout (--xgrammar), or --no-grammar."
    fi
  else
    say "Fetching xgrammar $XGRAMMAR_TAG with its submodules into $xg"
    run_cmd mkdir -p "$(dirname -- "$xg")"
    run_cmd git -c advice.detachedHead=false clone --branch "$XGRAMMAR_TAG" --recurse-submodules "$XGRAMMAR_REPO" "$xg" || grammar_fail "Cloning xgrammar $XGRAMMAR_TAG failed"
  fi
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] git -C $xg rev-parse HEAD  # must equal $XGRAMMAR_COMMIT (xgrammar $XGRAMMAR_TAG)"
  else
    head="$(git -C "$xg" rev-parse HEAD 2>/dev/null || true)"
    [[ "$head" == "$XGRAMMAR_COMMIT" ]] || die "$xg is at ${head:-no commit}, but xgrammar $XGRAMMAR_TAG is $XGRAMMAR_COMMIT. Pass a checkout of that tag with --xgrammar, or --no-grammar."
    git -C "$xg" submodule update --init --recursive || grammar_fail "Fetching xgrammar's submodules failed"
  fi
  say "Building $GRAMMAR_LIB from xgrammar $XGRAMMAR_TAG"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[dry-run] (cd %q &&' "$ENGINE_DIR"
    printf ' %q' "${ZIG:-zig}" build grammar -Doptimize=safe "-Dnvcc=${NVCC:-nvcc}" "-Dsm=$PRESET_SM" "-Dxgrammar=$xg" -p out
    printf ')\n'
    GRAMMAR_STATE="built"
    return 0
  fi
  (cd "$ENGINE_DIR" && "$ZIG" build grammar -Doptimize=safe "-Dnvcc=$NVCC" "-Dsm=$PRESET_SM" "-Dxgrammar=$xg" -p out) \
    || grammar_fail "zig build grammar failed"
  lib="$(grammar_lib_of "$ENGINE_BIN")"
  [[ -n "$lib" ]] || grammar_fail "zig build grammar finished, but $ENGINE_DIR/out/native/lib/$GRAMMAR_LIB is missing"
  say "Grammar library: $lib (xgrammar $XGRAMMAR_TAG, $XGRAMMAR_COMMIT, SHA-256 $(sha256_of "$lib"))"
  GRAMMAR_STATE="built"
}
# Builds are not byte-reproducible (the binary embeds build paths), so no binary is compared with the SHA-256
# values in ENGINE_PIN.json: they identify the release gate binaries. A build made here is identified by its
# verified source commit (and the stamp below); any binary is checked by running it: tools/token_check.py
# against the README launch, or tools/verify.sh.
note_engine_bin() { # path, built-here(0|1)
  local bin="$1" built="$2" actual="" sha_text=""
  if [[ "$DRY_RUN" -eq 0 ]]; then
    actual="$(sha256_of "$bin")"
    sha_text=" (SHA-256 $actual)"
  fi
  if [[ "$built" -eq 1 ]]; then
    say "Engine built from the pinned commit $ENGINE_COMMIT$sha_text. A fresh build hashes differently from the gate binaries in ENGINE_PIN.json, which is expected; check it by running it (tools/token_check.py or tools/verify.sh)."
  elif [[ "$ALLOW_UNPINNED_ENGINE" -eq 1 ]]; then
    say "WARNING: using $bin$sha_text as given (--allow-unpinned-engine). Its source commit is not checked; check the running server with tools/token_check.py or tools/verify.sh."
  fi
  ENGINE_BIN_ACTUAL_SHA="$actual"
}

fetch_zig() {
  local sha url tarball
  case "$HOST_ARCH" in
    x86_64) sha="$ZIG_SHA256_X86_64" ;;
    aarch64) sha="$ZIG_SHA256_AARCH64" ;;
  esac
  url="https://ziglang.org/download/$ZIG_VERSION_PINNED/zig-$HOST_ARCH-linux-$ZIG_VERSION_PINNED.tar.xz"
  tarball="$TOOLCHAIN_DIR/zig-$HOST_ARCH-linux-$ZIG_VERSION_PINNED.tar.xz"
  say "Fetching Zig $ZIG_VERSION_PINNED from $url"
  run_cmd mkdir -p "$TOOLCHAIN_DIR"
  run_cmd curl -fL --retry 3 -o "$tarball" "$url"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    [[ "$(sha256_of "$tarball")" == "$sha" ]] || die "Zig tarball SHA-256 mismatch for $tarball (expected $sha). Move it away and re-run."
  fi
  run_cmd tar -C "$TOOLCHAIN_DIR" -xJf "$tarball"
  ZIG="$ZIG_FROM_TOOLCHAIN"
}

if [[ "$SKIP_ENGINE" -eq 1 ]]; then
  say "Skipping the engine (--skip-engine)."
elif [[ -n "$ENGINE_BIN" ]]; then
  note_engine_bin "$ENGINE_BIN" 0
  if [[ "$NO_GRAMMAR" -eq 1 ]]; then
    GRAMMAR_STATE="skipped"
  elif GRAMMAR_PATH="$(grammar_lib_of "$ENGINE_BIN")" && [[ -n "$GRAMMAR_PATH" ]]; then
    say "Grammar library: $GRAMMAR_PATH"
    GRAMMAR_STATE="present"
  else
    say "WARNING: no $GRAMMAR_LIB beside $ENGINE_BIN (in ../lib or its own folder). This installer builds it only together with the engine: drop --engine-bin, or build it in the checkout this binary came from with: zig build grammar -Dxgrammar=<xgrammar $XGRAMMAR_TAG checkout> (same -D flags and -p as the engine build)."
    GRAMMAR_STATE="missing"
  fi
else
  [[ -n "$ZIG" ]] || fetch_zig
  if [[ -d "$ENGINE_DIR/.git" || -f "$ENGINE_DIR/.git" ]]; then  # a worktree or submodule has a .git file
    if [[ -n "$(git -C "$ENGINE_DIR" status --porcelain --untracked-files=no 2>/dev/null)" ]]; then
      die "$ENGINE_DIR has local changes. Use a clean checkout (or another --engine-dir) for a pinned build."
    fi
    if [[ "$(git -C "$ENGINE_DIR" rev-parse HEAD 2>/dev/null)" != "$ENGINE_COMMIT" ]]; then
      say "Checking out the pinned commit $ENGINE_COMMIT in $ENGINE_DIR"
      run_cmd git -C "$ENGINE_DIR" fetch --depth 1 origin "$ENGINE_COMMIT"
      run_cmd git -C "$ENGINE_DIR" checkout --detach "$ENGINE_COMMIT"
    fi
  elif [[ -e "$ENGINE_DIR" ]]; then
    die "$ENGINE_DIR exists and is not a git checkout. Pass another --engine-dir."
  else
    say "Fetching $ENGINE_REPO @ $ENGINE_COMMIT"
    run_cmd mkdir -p "$ENGINE_DIR"
    run_cmd git -C "$ENGINE_DIR" init -q
    run_cmd git -C "$ENGINE_DIR" remote add origin "$ENGINE_REPO"
    run_cmd git -C "$ENGINE_DIR" fetch --depth 1 origin "$ENGINE_COMMIT"
    run_cmd git -C "$ENGINE_DIR" checkout -q --detach FETCH_HEAD
  fi
  if [[ "$DRY_RUN" -eq 0 ]]; then
    ACTUAL_COMMIT="$(git -C "$ENGINE_DIR" rev-parse HEAD)"
    [[ "$ACTUAL_COMMIT" == "$ENGINE_COMMIT" ]] || die "pinned commit mismatch in $ENGINE_DIR: expected $ENGINE_COMMIT, got $ACTUAL_COMMIT."
    say "Verified engine commit: $ACTUAL_COMMIT"
  else
    echo "[dry-run] git -C $ENGINE_DIR rev-parse HEAD  # must equal $ENGINE_COMMIT"
  fi
  # The documented build command (README "Quick start", ENGINE_PIN.json engine.build).
  say "Building tensorfold-native for sm_$PRESET_SM (a full install took about 7 to 8 minutes on DGX Spark)"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[dry-run] (cd %q &&' "$ENGINE_DIR"
    printf ' %q' "${ZIG:-zig}" build native -Doptimize=safe "-Dnvcc=${NVCC:-nvcc}" "-Dsm=$PRESET_SM" -p out
    printf ')\n'
  else
    (cd "$ENGINE_DIR" && "$ZIG" build native -Doptimize=safe "-Dnvcc=$NVCC" "-Dsm=$PRESET_SM" -p out)
  fi
  ENGINE_BIN="$ENGINE_DIR/out/native/bin/tensorfold-native"
  [[ "$DRY_RUN" -eq 1 || -x "$ENGINE_BIN" ]] || die "the build finished but $ENGINE_BIN is missing."
  note_engine_bin "$ENGINE_BIN" 1
  if [[ "$DRY_RUN" -eq 0 ]]; then
    # Lets tools/start.sh recognise this binary as built from the pinned commit.
    printf 'commit=%s\nsm=%s\nsha256=%s\n' "$ENGINE_COMMIT" "$PRESET_SM" "$ENGINE_BIN_ACTUAL_SHA" >"$(dirname -- "$ENGINE_BIN")/$STAMP_NAME"
  fi
  if [[ "$NO_GRAMMAR" -eq 1 ]]; then
    say "Skipping $GRAMMAR_LIB (--no-grammar)."
    GRAMMAR_STATE="skipped"
  else
    build_grammar
  fi
fi

# ---------------------------------------------------------------- packs
download_pack() { # name repo dir files...
  local name="$1" repo="$2" dir="$3"; shift 3
  local try
  say "Downloading $repo into $dir"
  run_cmd mkdir -p "$dir"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    run_cmd "${HF_CLI:-hf}" download "$repo" "$@" --local-dir "$dir"
    return 0
  fi
  # Three tries with backoff; hf resumes partial files, and its own error is printed above each retry.
  for try in 1 2 3; do
    if "$HF_CLI" download "$repo" "$@" --local-dir "$dir"; then return 0; fi
    [[ "$try" -lt 3 ]] || break
    say "hf download of $repo failed (attempt $try of 3, error above); retrying in $((5 * 2 ** try)) s"
    sleep $((5 * 2 ** try))
  done
  die "hf download of $repo failed 3 times (error above). Check the network and re-run; finished files are kept and verified."
}

verify_pack() { # name file bytes sha dir files...
  local name="$1" file="$2" bytes="$3" sha="$4" dir="$5"; shift 5
  local f missing=() listed
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] sha256($dir/$file) == $sha ($bytes bytes); companions: $*"
    return 0
  fi
  [[ "$(file_size_bytes "$dir/$file")" == "$bytes" ]] || die "$dir/$file has the wrong size (expected $bytes bytes). Move it away and re-run."
  say "Verifying SHA-256 of $dir/$file (cached after the first run)"
  [[ "$(cached_sha256 "$dir/$file")" == "$sha" ]] || die "SHA-256 mismatch for $dir/$file (expected $sha). The file is corrupt; move it away and re-run."
  if [[ -f "$dir/$file.sha256" ]]; then
    listed="$(awk '{print $1; exit}' "$dir/$file.sha256")"
    [[ "$listed" == "$sha" ]] || die "$dir/$file.sha256 lists $listed, ENGINE_PIN.json pins $sha. Report this to the maintainers."
  fi
  for f in "$@"; do
    [[ "$f" == *.sha256 ]] && continue
    [[ -f "$dir/$f" ]] || missing+=("$f")
  done
  if [[ ${#missing[@]} -gt 0 ]]; then
    die "$dir is missing ${missing[*]}. TensorFold loads the folder, not the bare .fitq file; re-run to fetch them."
  fi
  say "SHA-256 OK: $name ($sha)"
}

# Every source file the pack header lists must match its size and SHA-256 there; TensorFold checks the same.
verify_sources() { # dir
  local dir="$1" line n b s rest
  [[ ${#SOURCE_LINES[@]} -gt 0 ]] || return 0
  for line in "${SOURCE_LINES[@]}"; do
    n="${line%%$'\t'*}"; rest="${line#*$'\t'}"; b="${rest%%$'\t'*}"; s="${rest#*$'\t'}"
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "[dry-run] sha256($dir/$n) == $s ($b bytes, from the pack header)"
      continue
    fi
    [[ -f "$dir/$n" ]] || die "$dir/$n is missing; the pack header lists it as a source file. Re-run to fetch it."
    [[ "$(file_size_bytes "$dir/$n")" == "$b" && "$(sha256_of "$dir/$n")" == "$s" ]] \
      || die "$dir/$n differs from the pack header (expected $b bytes, SHA-256 $s). TensorFold would refuse the folder; move the file away and re-run."
  done
  say "Source files OK: ${#SOURCE_LINES[@]} files match the pack header"
}

ensure_pack() { # name repo file bytes sha dir files(space separated)
  local name="$1" repo="$2" file="$3" bytes="$4" sha="$5" dir="$6" files="$7" f fetch=()
  # shellcheck disable=SC2206
  local all=($files)
  if [[ " ${DOWNLOADS[*]-} " == *" $name "* ]]; then
    download_pack "$name" "$repo" "$dir" "${all[@]}"
  else
    say "Reusing $dir/$file (never re-downloaded)"
    for f in "${all[@]}"; do [[ -f "$dir/$f" ]] || fetch+=("$f"); done
    if [[ ${#fetch[@]} -gt 0 ]]; then
      hf_api "$repo" /dev/null
      if [[ "$HTTP_CODE" == "200" ]]; then
        HF_CLI="${HF_CLI:-$(command -v hf || command -v huggingface-cli || true)}"
        [[ -n "$HF_CLI" || ! -x "$VENV_DIR/bin/hf" ]] || HF_CLI="$VENV_DIR/bin/hf"
        [[ -n "$HF_CLI" || "$DRY_RUN" -eq 1 ]] || die "$dir is missing ${fetch[*]}, and the Hugging Face CLI ('hf') is not installed. Re-run after: $VENV_DIR/bin/pip install \"huggingface_hub[cli]\""
        download_pack "$name" "$repo" "$dir" "${fetch[@]}"
      fi
    fi
  fi
  verify_pack "$name" "$file" "$bytes" "$sha" "$dir" "${all[@]}"
}

if [[ "$SKIP_WEIGHTS" -eq 1 ]]; then
  say "Skipping packs (--skip-weights)."
else
  [[ "$DRY_RUN" -eq 1 ]] || mkdir -p "$WEIGHTS_DIR"
  PACK_ALL_FILES="$PACK_FILES"
  for line in ${SOURCE_LINES[@]+"${SOURCE_LINES[@]}"}; do
    n="${line%%$'\t'*}"
    [[ " $PACK_ALL_FILES " == *" $n "* ]] || PACK_ALL_FILES+=" $n"
  done
  ensure_pack "$PACK_NAME" "$PACK_REPO" "$PACK_FILE" "$PACK_BYTES" "$PACK_SHA256" "$PACK_DIR" "$PACK_ALL_FILES"
  verify_sources "$PACK_DIR"
  if [[ -n "$DRAFTER_DIR" ]]; then
    ensure_pack "$DRAFTER_NAME" "$DRAFTER_REPO" "$DRAFTER_FILE" "$DRAFTER_BYTES" "$DRAFTER_SHA256" "$DRAFTER_DIR" "$DRAFTER_FILES"
  fi
fi

GRAMMAR_GAP=""
case "$GRAMMAR_STATE" in
  skipped|missing) GRAMMAR_GAP="Not available on this install: structured output (response_format json_object or json_schema, guided_*) and tool calls with tool_choice \"required\" or a named function; the server refuses them with HTTP 400 until $GRAMMAR_LIB sits in the engine's ../lib. Plain chat works. Re-run without --no-grammar (and without --engine-bin) to build it." ;;
esac

START_CMD="./tools/start.sh --preset $PRESET_NAME"
DEFAULT_ENGINE_BIN="$ROOT_DIR/engine/TensorFold/out/native/bin/tensorfold-native"
if [[ -n "$ENGINE_BIN" && "$ENGINE_BIN" != "$DEFAULT_ENGINE_BIN" ]]; then
  START_CMD+=" --engine-bin $ENGINE_BIN"
  # A build made here carries its stamp, which start.sh accepts; only a binary the user gave needs the flag.
  if [[ "$ENGINE_BIN_GIVEN" -eq 1 ]]; then START_CMD+=" --allow-unpinned-engine"; fi
fi
if [[ "$WEIGHTS_DIR" != "$ROOT_DIR/weights" ]]; then
  START_CMD+=" --weights-dir $WEIGHTS_DIR"
fi
MODEL_FLAG=""
[[ "$PACK_DIR" == "$WEIGHTS_DIR/$PACK_NAME" ]] || MODEL_FLAG=" --model $PACK_DIR"
START_CMD+="$MODEL_FLAG"
if [[ "$DRY_RUN" -eq 1 ]]; then
  [[ -z "$GRAMMAR_GAP" ]] || echo "[dry-run] $GRAMMAR_GAP"
  echo "[dry-run] Launch: $START_CMD"
  [[ "$SKIP_AKTOR_VERIFY" -eq 1 ]] || echo "[dry-run] Benchmark: ./tools/verify.sh --preset $PRESET_NAME$MODEL_FLAG"
  exit 0
fi
[[ -z "$GRAMMAR_GAP" ]] || say "WARNING: $GRAMMAR_GAP"
say "Ready. Start the server with: $START_CMD"
if [[ "$SKIP_AKTOR_VERIFY" -eq 0 ]]; then
  VERIFY_CMD="./tools/verify.sh --preset $PRESET_NAME"
  [[ "$VENV_DIR" == "$ROOT_DIR/.venv" ]] || VERIFY_CMD+=" --venv $VENV_DIR"
  [[ "$WEIGHTS_DIR" == "$ROOT_DIR/weights" ]] || VERIFY_CMD+=" --weights-dir $WEIGHTS_DIR"
  VERIFY_CMD+="$MODEL_FLAG"
  say "Then benchmark it from a second shell: $VERIFY_CMD"
fi
