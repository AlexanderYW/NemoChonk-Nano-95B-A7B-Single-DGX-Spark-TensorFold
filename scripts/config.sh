# shellcheck shell=bash disable=SC2034
# Shared settings for start.sh, stop.sh and scripts/*.sh. A setting's value comes from the first of these that sets it:
#   1. the environment: `PORT=9000 ./start.sh`, `DRAFTS=mtp ./start.sh restart`
#   2. ./.env (KEY=value lines, read, never run)
if [[ -f .env ]]; then
  while IFS= read -r _line || [[ -n "$_line" ]]; do
    [[ "$_line" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    _key=${BASH_REMATCH[2]}; _value=${BASH_REMATCH[3]}
    if [[ "$_value" =~ ^\"([^\"]*)\"[[:space:]]*(#.*)?$ || "$_value" =~ ^\'([^\']*)\'[[:space:]]*(#.*)?$ ]]; then
      _value=${BASH_REMATCH[1]}
    else
      _value=${_value%%#*}; _value=${_value%"${_value##*[![:space:]]}"}
    fi
    [[ -n "${!_key+set}" ]] || export "$_key=$_value"
  done < .env
fi
unset _line _key _value

# Target checkpoint: Mistral AI / NVIDIA NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano).
# Architecture: 95B total / ~6.7B active MoE, native MXFP4 routed experts, BF16 dense/head/KV (loaded bit-exactly
# into TensorFold's lossless LBF11 BF16 representation), 3-Householder Gated Delta Products, NoPE DSA sparse MQA,
# and built-in MTP layer. ~63.3 GB (59 GiB) on disk.
MODEL_ID="${MODEL_ID:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"
_pin=1; [[ "$MODEL_ID" == mistralai/NemoChonk-Nano-95B-A7B-Preview ]] || _pin=0
(( ! _pin )) || : "${MODEL_REVISION:=734979ee6f2e51b194a223139ce58b00f7a6dde2}"
MODEL_REVISION="${MODEL_REVISION:-}"
unset _pin
CKPT_GIB=60

# Speculative drafter: TensorFold's official 5-layer BF16 DFlash2 block-diffusion drafter with CandidateSelector
# (Tree-DFlash2). 921.7M params (1.84 GB). Target verification is 100% lossless (exact greedy and exact speculative
# rejection sampling).
DRAFTER_ID="${DRAFTER_ID:-TensorFold/NemoChonk-Nano-95B-A7B-DFlash2}"
_dpin=1; [[ "$DRAFTER_ID" == TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 ]] || _dpin=0
(( ! _dpin )) || : "${DRAFTER_REVISION:=58774b4a72a121a0ed1dfdb33de1504649b11a3f}"
DRAFTER_REVISION="${DRAFTER_REVISION:-}"
unset _dpin
DRAFTER_GIB=2

# Drafting mode:
#   dflash2  (default) external 5-layer Tree-DFlash2 drafter (--drafter), 100% lossless target verification
#   mtp      checkpoint's built-in Tree-MTP with 32K UTF-8 shortlist, 100% lossless
#   0        no speculative drafting (--no-drafts)
DRAFTS="${DRAFTS:-dflash2}"

# Lossless CUDA SM12.1 (DGX Spark / GB10) performance flags — all default to 1 in TensorFold v1.4.8:
#   TF_NEMOCHONK_GRAPHS=1     CUDA Graph capture across verify widths r=1..16 (bit-exact)
#   TF_NEMOCHONK_SHORTLIST=1  64K UTF-8 draft shortlist for DFlash2 / 32K for MTP (drafts only; target verify is exact)
#   TF_NEMOCHONK_MTP=1        built-in MTP when DRAFTS=mtp (automatically disabled when --drafter is set)
export TF_NEMOCHONK_GRAPHS="${TF_NEMOCHONK_GRAPHS:-1}"
export TF_NEMOCHONK_SHORTLIST="${TF_NEMOCHONK_SHORTLIST:-1}"
export TF_NEMOCHONK_MTP="${TF_NEMOCHONK_MTP:-1}"
export TF_NEMOCHONK_DF2_GB10_COSTS="${TF_NEMOCHONK_DF2_GB10_COSTS:-1}"
export TF_NEMOCHONK_DF2_SHORTLIST_VOCAB="${TF_NEMOCHONK_DF2_SHORTLIST_VOCAB:-32768}"
export TF_NEMOCHONK_DF2_QUANT="${TF_NEMOCHONK_DF2_QUANT:-q4}"

# Engine: built from TensorFold source at TF_REF (v1.4.8) with Zig 0.17.0 and nvcc for SM12.1.
# The NemoChonk CUDA backend is built via `zig build nemochonk-cuda-serve` (producing `tensorfold-nemochonk`) with
# embedded sm_121 fatbins for all 16 NemoChonk kernels including Tree-DFlash2 (`nc_dflash2.cu`).
# v1.4.8 includes SM12.1 exactness fixes (3d015573c9), Tekken v15 grammar / parallel Tree-MTP (3e45641271),
# bare Mistral tool-call recovery (80ce935ce9), Tekken v15 json_schema / canonical tools (9aee5eed14),
# and Blackwell sm_121 cp.async + swizzled ldmatrix MMA, LBF11, GDP, and DSA speedups (bebf87c4cf).
TF_REPO="${TF_REPO:-https://github.com/ashhart/TensorFold.git}"
TF_REF="${TF_REF:-f72ae86d445fb05215bf9e0b594ab8bc2813db0c}"
ZIG_VERSION="${ZIG_VERSION:-0.17.0}"
ZIG_SHA256="${ZIG_SHA256:-9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8}"
TF_RELEASE_VERSION="${TF_RELEASE_VERSION:-1.4.8}"
TF_RELEASE_URL="${TF_RELEASE_URL:-https://github.com/ashhart/TensorFold/releases/download/v${TF_RELEASE_VERSION}/tensorfold-${TF_RELEASE_VERSION}-linux-aarch64.tar.gz}"
TF_RELEASE_AARCH64_SHA256="${TF_RELEASE_AARCH64_SHA256:-fb60fe4663ece0e82bc77ec032b07b84d7f9f2fdac834b4c2373c13f52e6c4cc}"
TF_SM="${TF_SM:-121}"
BASE_IMAGE="${BASE_IMAGE:-nvcr.io/nvidia/pytorch:26.07-py3}"
TF_TAG="v${TF_RELEASE_VERSION}-sm${TF_SM}"
IMAGE="${IMAGE:-tensorfold-nemochonk:${TF_TAG}}"
image_hash() {
  ( cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
    cat patches/*.patch 2>/dev/null || true
    sed -n "/<<'DOCKERFILE'/,/^DOCKERFILE\$/p" scripts/prepare.sh
    echo "$TF_REPO $TF_REF zig-$ZIG_VERSION $ZIG_SHA256 sm$TF_SM $TF_RELEASE_URL $TF_RELEASE_AARCH64_SHA256 $BASE_IMAGE"
  ) | sha256sum | cut -c1-12
}
CONTAINER_NAME="${CONTAINER_NAME:-nemochonk-tf}"

SERVED_NAME="${SERVED_NAME:-nemochonk-nano-95b}"
# TensorFold v1.4.8 refuses to bind 0.0.0.0 without TENSORFOLD_API_KEY.
# Default to loopback (127.0.0.1) when no API key is configured; set HOST=0.0.0.0 + TENSORFOLD_API_KEY for LAN access.
if [[ -n "${TENSORFOLD_API_KEY:-}" ]]; then
  HOST="${HOST:-0.0.0.0}"
else
  HOST="${HOST:-127.0.0.1}"
fi
PORT="${PORT:-8888}"
# Context window: 131072 by default (matches NemoChonk's long-context Spark sweet spot; max_position_embeddings is up to 1M).
CONTEXT="${CONTEXT:-131072}"
# Concurrent streams: 1..8 (hard limit in TensorFold's NemoChonk CUDA serve_engine.zig).
PARALLEL="${PARALLEL:-4}"
# Prompt cache GiB: holds target state + 5-layer DFlash2 KV-ring snapshots for bit-identical warm-turn resume.
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-16}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
# Sampling defaults (a request's own values win). Mistral 5 recommends temperature=1.0, top_p=1.0 (min_p=0.005).
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-1.0}"
TOP_K="${TOP_K:-0}"
# Keep this much MemAvailable free when sizing pools / checking startup memory.
export TENSORFOLD_MEMORY_RESERVE_GIB="${TENSORFOLD_MEMORY_RESERVE_GIB:-8}"
export TENSORFOLD_NO_UPDATE_CHECK="${TENSORFOLD_NO_UPDATE_CHECK:-1}"

# Vision (Pixtral 30-layer ViT): enabled by default (~1.5 GiB VRAM incl. scratch). Audio and video are not in this model.
VISION="${VISION:-1}"
VISION_IMAGE_TOKENS="${VISION_IMAGE_TOKENS:-}"
VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-}"
VISION_IMAGE_SHARE="${VISION_IMAGE_SHARE:-}"

# Memory estimate for a 121 GiB visible DGX Spark (GB10 unified memory):
#   Target weights (~59 GiB) + optional DFlash2 (~2 GiB) + optional Pixtral ViT (~2 GiB) + KV/state/prompt-cache + 8 GiB reserve.
_default_weights_gib=60
[[ "$DRAFTS" == dflash2 ]] && _default_weights_gib=62
[[ "$VISION" == 1 ]] && _default_weights_gib=$((_default_weights_gib + 2))
WEIGHTS_GIB="${WEIGHTS_GIB:-$_default_weights_gib}"
unset _default_weights_gib
MEM_NEED_GIB="${MEM_NEED_GIB:-}"
MEM_FLOOR_GIB="${MEM_FLOOR_GIB:-$TENSORFOLD_MEMORY_RESERVE_GIB}"
mem_need_gib() {
  local raw=${1:-${PROMPT_CACHE_GIB:-16}} cache
  if [[ "$raw" =~ ^([0-9]+)(\.([0-9]+))?$ ]]; then
    cache=${BASH_REMATCH[1]}
    [[ -n "${BASH_REMATCH[3]}" && "${BASH_REMATCH[3]}" =~ [1-9] ]] && cache=$((cache + 1))
  else
    cache=16
  fi
  echo $(( WEIGHTS_GIB + cache + MEM_FLOOR_GIB + 4 ))
}

HF_CACHE="${HF_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}}"
KERNEL_CACHE="${KERNEL_CACHE:-$HOME/.cache/tensorfold-nemochonk}"
STATE_DIR="${STATE_DIR:-$HOME/.local/state/nemochonk-tf}"
LOG_DIR="${LOG_DIR:-$HOME/.cache/tensorfold-nemochonk/logs}"
MIN_FREE_GB="${MIN_FREE_GB:-$((CKPT_GIB + DRAFTER_GIB + 10))}"
IMAGE_FREE_GB="${IMAGE_FREE_GB:-5}"

_c() { [[ -t "$1" ]] && printf '\033[%sm' "$2" || true; }
log()  { printf '%s[%s]%s %s\n' "$(_c 1 '1;36')" "$(basename "$0")" "$(_c 1 0)" "$*"; }
warn() { printf '%s[%s] WARN:%s %s\n' "$(_c 2 '1;33')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; }
die()  { printf '%s[%s] ERROR:%s %s\n' "$(_c 2 '1;31')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; exit 1; }

[[ -z "${HF_TOKEN:-}" ]] || export HF_TOKEN
repo_cache_dir() { echo "$HF_CACHE/hub/models--${1//\//--}"; }
repo_rev() {
  local id=$1 pin=$2
  if [[ -n "$pin" ]]; then echo "$pin"
  else cat "$(repo_cache_dir "$id")/refs/main" 2>/dev/null; fi
}
repo_sub() {
  local id=$1 pin=$2
  echo "hub/models--${id//\//--}/snapshots/$(repo_rev "$id" "$pin")"
}
model_cache_dir()   { repo_cache_dir "$MODEL_ID"; }
snapshot_rev()      { repo_rev "$MODEL_ID" "$MODEL_REVISION"; }
model_sub()         { repo_sub "$MODEL_ID" "$MODEL_REVISION"; }
drafter_cache_dir() { repo_cache_dir "$DRAFTER_ID"; }
drafter_rev()       { repo_rev "$DRAFTER_ID" "$DRAFTER_REVISION"; }
drafter_sub()       { repo_sub "$DRAFTER_ID" "$DRAFTER_REVISION"; }

PREPARED_MARKER="$STATE_DIR/prepared"
prepared_state() {
  local label drafter_state="none"
  label=$(docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null || echo missing)
  [[ "$DRAFTS" == dflash2 ]] && drafter_state="$DRAFTER_ID@$(drafter_rev)"
  echo "model=$MODEL_ID@$(snapshot_rev) drafter=$drafter_state image=$label hash=$(image_hash)"
}
