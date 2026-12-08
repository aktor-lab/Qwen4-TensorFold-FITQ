#!/usr/bin/env bash
# Benchmark a running Qwen4-35B-A3B FITQ server with aktor-verify (one command after tools/start.sh)
# Equal collaborators: Lasse (Maxrio9 / @lasse_ai) & Niklas Lenz (Nipale-ai / @niklaslenz_ai)
#
# Runs the aktor-verify version that scripts/install.sh installed (pinned, wheel SHA-256 checked) against
# the server that tools/start.sh started, with the repo's manifest for the preset's pack:
#   aktor-verify --url http://<host>:<port>/v1 --recipe aktor/qwen4-fitq-<bpw>bpw.aktor.json \
#                --engine-version <pinned commit, 8 chars> --weights <model folder>/model.fitq --yes
# aktor-verify writes ./aktor-receipt-<date>-<id>/receipt.json (SHA-256 sealed) and receipt.png, fully
# local. Its exit code is passed through: 0 ok, 1 tool error, 2 a sanity check failed, 3 below the
# recipe's expected range. Before it, one structured-output request (response_format json_schema) must
# return schema-valid JSON; otherwise verify.sh stops with exit 2 and does not run aktor-verify.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
HELPER="$SCRIPT_DIR/fitq_presets.py"

PIN_FILE="$ROOT_DIR/ENGINE_PIN.json"
PRESET="${FITQ_PRESET:-auto}"
VENV_DIR="${FITQ_VENV:-$ROOT_DIR/.venv}"
WEIGHTS_DIR="${FITQ_WEIGHTS_DIR:-$ROOT_DIR/weights}"
MODEL_DIR="${FITQ_MODEL:-}"
HOST="127.0.0.1"
PORT="8000"
URL=""
DRY_RUN=0
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: tools/verify.sh [--preset NAME|auto] [options] [-- <extra aktor-verify flags>]

Measures the server started by tools/start.sh with aktor-verify and writes a sealed receipt
(./aktor-receipt-<date>-<id>/receipt.json and receipt.png). Use the same --preset, --host, --port,
--weights-dir and --model as for tools/start.sh. For cold benchmark runs matching the repo receipts
(thinking off, prefix cache off), start the server with: ./tools/start.sh --bench.

Options:
  --preset NAME        Preset name or auto (env FITQ_PRESET; default: auto, detected with nvidia-smi)
  --host ADDR          Server address (default: 127.0.0.1)
  --port PORT          Server port (default: 8000)
  --url URL            Full base URL instead of --host/--port (for example http://127.0.0.1:8000/v1)
  --weights-dir PATH   Folder holding one sub-folder per pack (env FITQ_WEIGHTS_DIR; default: ./weights)
  --model DIR          Target pack folder the server loaded (env FITQ_MODEL)
  --venv PATH          Tools environment from scripts/install.sh (env FITQ_VENV; default: ./.venv)
  --dry-run            Print the aktor-verify command and exit
  -h, --help           Show this help text
EOF
}

while (( $# > 0 )); do
  case "$1" in
    --preset)      PRESET="${2:?missing value for --preset}"; shift 2 ;;
    --host)        HOST="${2:?missing value for --host}"; shift 2 ;;
    --port)        PORT="${2:?missing value for --port}"; shift 2 ;;
    --url)         URL="${2:?missing value for --url}"; shift 2 ;;
    --weights-dir) WEIGHTS_DIR="${2:?missing value for --weights-dir}"; shift 2 ;;
    --model)       MODEL_DIR="${2:?missing value for --model}"; shift 2 ;;
    --venv)        VENV_DIR="${2:?missing value for --venv}"; shift 2 ;;
    --dry-run)     DRY_RUN=1; shift ;;
    -h|--help)     usage; exit 0 ;;
    --)            shift; EXTRA_ARGS+=("$@"); break ;;
    *)             echo "Error: unknown option $1 (pass aktor-verify flags after --)." >&2; usage >&2; exit 2 ;;
  esac
done

die() { echo "Error: $*" >&2; exit 1; }
command -v python3 >/dev/null 2>&1 || die "python3 (3.11 or newer) is required."

if [[ "$PRESET" == "auto" ]]; then
  GPU_LINE=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_LINE="$(nvidia-smi -i 0 --query-gpu=compute_cap,memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)"
  fi
  [[ -n "$GPU_LINE" ]] || die "no NVIDIA GPU visible (nvidia-smi). Pass --preset <name>, the same as for tools/start.sh."
  IFS=',' read -r GPU_CAP GPU_VRAM_MIB <<<"$GPU_LINE"
  GPU_CAP="$(echo "$GPU_CAP" | tr -d ' ')"; GPU_VRAM_MIB="$(echo "$GPU_VRAM_MIB" | tr -dc '0-9')"
  eval "$(python3 "$HELPER" --pin "$PIN_FILE" detect --compute-cap "$GPU_CAP" ${GPU_VRAM_MIB:+--vram-mib "$GPU_VRAM_MIB"})"
  [[ "$DETECT_STATUS" == "covered" ]] || die "this card has no preset yet ($DETECT_LABEL). See tools/start.sh --list-presets."
  PRESET="$DETECT_PRESET"
fi

RESOLVED="$(python3 "$HELPER" --pin "$PIN_FILE" resolve "$PRESET")" || exit 2
eval "$RESOLVED"

[[ -n "$MODEL_DIR" ]] || MODEL_DIR="$WEIGHTS_DIR/$PACK_NAME"
[[ -n "$URL" ]] || URL="http://$HOST:$PORT/v1"
MANIFEST="$ROOT_DIR/aktor/qwen4-fitq-${PACK_BPW}bpw.aktor.json"
TOOL="$VENV_DIR/bin/aktor-verify"

CMD=("$TOOL" --url "$URL" --recipe "$MANIFEST" --engine-version "${ENGINE_COMMIT:0:8}"
     --weights "$MODEL_DIR/$PACK_FILE" --yes)
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

# One structured-output request (response_format json_schema) before the benchmark. It needs the engine's
# grammar library libtfgrammar.so; a server without it answers HTTP 400, which stops verify.sh with exit 2.
structured_check() {
  python3 -I - "$URL" <<'PY'
import json, sys, urllib.error, urllib.request

url = sys.argv[1].rstrip("/")


def call(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


try:
    model = call("/models")["data"][0]["id"]
    schema = {"type": "object", "properties": {"city": {"type": "string"}},
              "required": ["city"], "additionalProperties": False}
    reply = call("/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": "What is the capital of France? Answer as JSON."}],
        "max_tokens": 64,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_schema", "json_schema": {"name": "capital", "strict": True, "schema": schema}},
    })
except urllib.error.HTTPError as e:
    print(f"[verify] FAIL structured output: HTTP {e.code}: {e.read().decode(errors='replace')[:600]}", file=sys.stderr)
    print("[verify] libtfgrammar.so is probably missing beside the server; re-run ./scripts/install.sh.", file=sys.stderr)
    sys.exit(1)
except Exception as e:  # server down, bad JSON
    print(f"[verify] FAIL structured output: {e}", file=sys.stderr)
    sys.exit(1)
choice = reply["choices"][0]
text = choice["message"].get("content") or ""
try:
    value = json.loads(text)
    ok = isinstance(value, dict) and isinstance(value.get("city"), str) and set(value) == {"city"}
except ValueError:
    ok = False
if not ok:
    print(f"[verify] FAIL structured output: reply does not match the schema "
          f"(finish_reason {choice.get('finish_reason')}): {text[:300]!r}", file=sys.stderr)
    sys.exit(1)
print(f"[verify] Structured output OK: {text.strip()}", file=sys.stderr)
PY
}

if (( DRY_RUN )); then
  echo "# first: one POST $URL/chat/completions with response_format json_schema (must return schema-valid JSON)"
  printf '%q' "${CMD[0]}"; printf ' %q' "${CMD[@]:1}"; printf '\n'
  exit 0
fi

[[ -x "$TOOL" ]] || die "aktor-verify is not installed in $VENV_DIR. Run ./scripts/install.sh (it installs the tested version)."
[[ -f "$MANIFEST" ]] || die "the aktor-verify manifest $MANIFEST is not in this checkout."
[[ -f "$MODEL_DIR/$PACK_FILE" ]] || die "$MODEL_DIR/$PACK_FILE not found. Pass --model with the folder the server loaded."

echo "[verify] Preset $PRESET_NAME, server $URL, manifest aktor/$(basename -- "$MANIFEST")" >&2
structured_check || exit 2
exec "${CMD[@]}"
