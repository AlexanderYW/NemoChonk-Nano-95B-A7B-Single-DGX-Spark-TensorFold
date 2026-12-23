#!/usr/bin/env bash
# Serve NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano) with TensorFold v1.4.8's native CUDA SM12.1 engine
# and TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 speculative drafter on one DGX Spark (128 GB, GB10).
#
# Usage: ./start.sh [restart] [extra tensorfold-nemochonk serve args]
#   ./start.sh                                 # Tree-DFlash2 (100% lossless), 131k ctx, 4 streams, 16 GiB prompt cache
#   ./start.sh restart                         # stop, then start again; args are validated before stopping
#   ./start.sh restart --context 262144        # larger context window
#   DRAFTS=mtp ./start.sh restart              # built-in Tree-MTP (32K UTF-8 shortlist) instead of DFlash2
#   DRAFTS=0 ./start.sh restart                # plain decode (--no-drafts)
#   DRY_RUN=1 ./start.sh                       # print the docker command and exit
# Extra arguments go to tensorfold-nemochonk serve after the defaults, so they win.
# Settings, from the environment or ./.env (scripts/config.sh):
#   serving  DRAFTS (dflash2 | mtp | 0), CONTEXT, PARALLEL, PROMPT_CACHE_GIB, MAX_TOKENS, TEMPERATURE, TOP_P, TOP_K, SERVED_NAME, HOST, PORT
#   files    MODEL_ID, MODEL_REVISION, DRAFTER_ID, DRAFTER_REVISION, HF_CACHE, KERNEL_CACHE, STATE_DIR
#   image    IMAGE, TF_RELEASE_VERSION, TF_REF, BASE_IMAGE, CONTAINER_NAME
#   setup    PREPARE (auto | 1 | 0), FOREGROUND=1, WAIT_TIMEOUT, DRY_RUN=1, MEM_NEED_GIB, MEM_CHECK=0
#   engine   every TENSORFOLD_* and TF_* variable goes into the container (TENSORFOLD_API_KEY by name only)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
WAIT_TIMEOUT="${WAIT_TIMEOUT:-1800}"
MODE=start
case "${1:-}" in
  restart) MODE=restart; shift ;;
  help) usage; exit 0 ;;
esac
USER_ARGS=()
for arg in "$@"; do
  case "$arg" in
    -h|--help) usage; exit 0 ;;
    *) USER_ARGS+=("$arg") ;;
  esac
done

[[ "$DRAFTS" =~ ^(dflash2|mtp|0)$ ]] || die "DRAFTS is dflash2, mtp, or 0, not $DRAFTS"
[[ "$VISION" =~ ^(0|1)$ ]] || die "VISION is 0 or 1, not $VISION"
[[ "$CONTEXT" =~ ^[1-9][0-9]*$ && "$CONTEXT" -le 1048576 ]] || die "CONTEXT is a token count up to 1048576, not $CONTEXT"
[[ "$PARALLEL" =~ ^[1-8]$ ]] || die "PARALLEL is 1 to 8, not $PARALLEL"
[[ "$PROMPT_CACHE_GIB" =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "PROMPT_CACHE_GIB is a non-negative number, not $PROMPT_CACHE_GIB"
[[ "$MAX_TOKENS" =~ ^[1-9][0-9]*$ ]] || die "MAX_TOKENS is a token count, not $MAX_TOKENS"
DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1

SERVE_ARGS=(
  --context "$CONTEXT"
  --parallel "$PARALLEL"
  --prompt-cache-gib "$PROMPT_CACHE_GIB"
  --max-tokens "$MAX_TOKENS"
  --temperature "$TEMPERATURE"
  --top-p "$TOP_P"
  --top-k "$TOP_K"
)
if [[ "$DRAFTS" == 0 ]]; then
  SERVE_ARGS+=(--no-drafts)
fi
if [[ "$VISION" == 1 ]]; then
  SERVE_ARGS+=(--vision)
  [[ -z "$VISION_IMAGE_TOKENS" ]] || SERVE_ARGS+=(--vision-image-tokens "$VISION_IMAGE_TOKENS")
  [[ -z "$VISION_MAX_IMAGES" ]] || SERVE_ARGS+=(--vision-max-images "$VISION_MAX_IMAGES")
  [[ -z "$VISION_IMAGE_SHARE" ]] || SERVE_ARGS+=(--vision-image-share "$VISION_IMAGE_SHARE")
fi

arg_value() {
  local flag=$1 value="" i
  local -a all=("${SERVE_ARGS[@]}" "${USER_ARGS[@]}")
  for (( i = 0; i < ${#all[@]}; i++ )); do
    case "${all[i]}" in
      "$flag") value="${all[i + 1]:-}" ;;
      "$flag="*) value="${all[i]#*=}" ;;
    esac
  done
  echo "$value"
}

EFF_HOST="$(arg_value --host)"; EFF_HOST="${EFF_HOST:-$HOST}"
EFF_PORT="$(arg_value --port)"; EFF_PORT="${EFF_PORT:-$PORT}"
API_HOST="$EFF_HOST"; [[ "$EFF_HOST" == 0.0.0.0 || "$EFF_HOST" == "::" ]] && API_HOST=127.0.0.1
[[ "$API_HOST" == *:* ]] && API_HOST="[$API_HOST]"
URL="http://$API_HOST:$EFF_PORT"
CURL_AUTH=()
if [[ -n "${TENSORFOLD_API_KEY:-}" ]]; then
  _first_key="${TENSORFOLD_API_KEY%%,*}"
  _first_key="${_first_key#"${_first_key%%[![:space:]]*}"}"
  _first_key="${_first_key%"${_first_key##*[![:space:]]}"}"
  [[ -z "$_first_key" ]] || CURL_AUTH=(-H "Authorization: Bearer $_first_key")
  unset _first_key
fi

running() { [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == true ]]; }
served_name() {
  curl -s --max-time 5 "${CURL_AUTH[@]}" "$URL/v1/models" 2>/dev/null |
    python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null
}

B=$'\033[1m'; M=$'\033[1;38;2;255;130;5m'; G=$'\033[1;32m'; D=$'\033[2m'; R=$'\033[0m'
[[ -t 1 ]] || { B=; M=; G=; D=; R=; }
source ./scripts/banner.sh
[[ -t 1 ]] && echo
banner
printf '\n%s  NemoChonk-Nano-95B-A7B on TensorFold v%s (%s)%s\n' "$M" "$TF_RELEASE_VERSION" "${TF_REF:0:7}" "$R"
printf '%s  %s · drafts %s · %s at once · %s-token window · %s GiB cache · port %s%s\n\n' \
  "$D" "$MODEL_ID" "$DRAFTS" "$(arg_value --parallel)" "$(arg_value --context)" "$(arg_value --prompt-cache-gib)" "$EFF_PORT" "$R"
STEPS=5
step() { printf '%s[%s/%s]%s %s%s%s\n' "$M" "$1" "$STEPS" "$R" "$B" "$2" "$R"; }

command -v docker >/dev/null || die "docker is not installed"
mkdir -p "$KERNEL_CACHE" "$STATE_DIR"
exec 8>"$STATE_DIR/start.lock"
flock -n 8 || die "another ./start.sh is already running; wait for it to finish"
(( DRY )) && log "DRY_RUN=1: printing the docker command; nothing is stopped or started"

if (( ! DRY )) && [[ "$MODE" == start ]] && running; then
  log "$CONTAINER_NAME is already running (model: $(served_name || echo "not answering yet"), port $PORT): nothing to do."
  log "Use ./start.sh restart to restart it, or ./stop.sh to stop it."
  exit 0
fi

step 1 "Setup: image, target checkpoint, and DFlash2 drafter"
if [[ "${PREPARE:-auto}" == 1 || ( "${PREPARE:-auto}" != 0 && "$(prepared_state 2>/dev/null)" != "$(cat "$PREPARED_MARKER" 2>/dev/null)" ) ]]; then
  if (( DRY )); then log "DRY_RUN: scripts/prepare.sh would run now"
  else
    log "Not ready yet: running scripts/prepare.sh"
    ./scripts/prepare.sh
  fi
else
  log "Ready: $IMAGE (hash $(image_hash)), $MODEL_ID, drafts=$DRAFTS"
fi
why="scripts/prepare.sh did not"; [[ "${PREPARE:-auto}" == 0 ]] && why="PREPARE=0 skipped scripts/prepare.sh, which would"
(( DRY )) && why="DRY_RUN: scripts/prepare.sh would"
missing() { if (( DRY )); then warn "$1"; else die "$1"; fi; }

have_image=1
docker image inspect "$IMAGE" >/dev/null 2>&1 || { have_image=0; missing "image $IMAGE missing: $why build it"; }
if (( have_image )); then
  kernels=$(docker image inspect -f '{{index .Config.Labels "tf.kernels"}}' "$IMAGE" 2>/dev/null || true)
  [[ "$kernels" == embedded ]] || missing "$IMAGE is not an image of this recipe (tf.kernels=${kernels:-?}): scripts/prepare.sh --rebuild"
fi
KCACHE=$(docker image inspect -f '{{index .Config.Labels "tf.hash"}}' "$IMAGE" 2>/dev/null || true)
[[ "$KCACHE" =~ ^[0-9a-f]{12}$ ]] || KCACHE=$(image_hash)

rev=$(snapshot_rev)
sub=$(model_sub)
if [[ ! -f "$HF_CACHE/$sub/params.json" && ! -f "$HF_CACHE/$sub/config.json" ]]; then
  missing "$MODEL_ID @ ${rev:0:8} not in $HF_CACHE ($sub): $why download it"
fi
MODEL_ARG="/root/.cache/huggingface/$sub"

if [[ "$DRAFTS" == dflash2 ]]; then
  drev=$(drafter_rev)
  dsub=$(drafter_sub)
  if [[ ! -f "$HF_CACHE/$dsub/model.safetensors" ]]; then
    missing "$DRAFTER_ID @ ${drev:0:8} not in $HF_CACHE ($dsub): $why download it"
  fi
  DRAFTER_ARG="/root/.cache/huggingface/$dsub"
  SERVE_ARGS+=(--drafter "$DRAFTER_ARG")
fi

ENV_ARGS=(-e HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}")
while IFS='=' read -r name _; do
  [[ "$name" == TENSORFOLD_API_KEY ]] && continue
  ENV_ARGS+=(-e "$name=${!name}")
done < <(env | grep -E '^(TENSORFOLD|TF)_[A-Z0-9_]+=' || true)
KEY_ARGS=(); [[ -z "${TENSORFOLD_API_KEY:-}" ]] || { export TENSORFOLD_API_KEY; KEY_ARGS=(-e TENSORFOLD_API_KEY); }

step 2 "Checks: arguments, previous server, port, memory"
if (( have_image )); then
  code=0
  docker run --rm --network none "${ENV_ARGS[@]}" "${KEY_ARGS[@]}" --entrypoint /opt/tensorfold/native/bin/tensorfold-nemochonk "$IMAGE" \
    serve /nonexistent/argument-check --name "$SERVED_NAME" --host "$HOST" --port "$PORT" "${SERVE_ARGS[@]}" "${USER_ARGS[@]}" \
    >/dev/null 2>"$STATE_DIR/args.err" || code=$?
  if (( code == 2 )) || ! grep -q 'neither a directory' "$STATE_DIR/args.err"; then
    if (( DRY )); then warn "DRY_RUN: tensorfold-nemochonk rejects these arguments: $(grep -v '^usage:' "$STATE_DIR/args.err" | tail -1)"
    else cat "$STATE_DIR/args.err" >&2; die "tensorfold-nemochonk serve rejects these arguments; nothing was changed"; fi
  fi
fi
if (( DRY )); then
  running && log "DRY_RUN: $CONTAINER_NAME is running; a real start would stop it first"
elif [[ "$MODE" == restart ]] && running; then
  ./stop.sh
elif [[ "$MODE" == start ]] && running; then
  log "A server was left running: stopping it, then starting"
  ./stop.sh
fi
if (( ! DRY )) && docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  log "Removing the previous container $CONTAINER_NAME"
  mkdir -p "$LOG_DIR"
  docker logs "$CONTAINER_NAME" > "$LOG_DIR/$(date +%Y%m%d-%H%M%S).log" 2>&1 || true
  docker rm -f "$CONTAINER_NAME" >/dev/null
fi
if ss -ltn "sport = :$EFF_PORT" 2>/dev/null | grep -q LISTEN; then
  (( DRY )) && log "DRY_RUN: port $EFF_PORT is in use" ||
    die "port $EFF_PORT is already in use: $(ss -ltnp "sport = :$EFF_PORT" 2>/dev/null | tail -n +2)"
fi
need_gib=${MEM_NEED_GIB:-$(mem_need_gib "$(arg_value --prompt-cache-gib)")}
avail_gb=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
if (( avail_gb >= need_gib )); then
  log "Arguments OK, port $EFF_PORT free, ${avail_gb} GiB memory available (needs ~$need_gib GiB at start)"
else
  msg="only ${avail_gb} GiB memory available; this configuration needs ~$need_gib GiB (MemAvailable)"
  if (( DRY )) || [[ "${MEM_CHECK:-1}" == 0 ]]; then warn "$msg"; else die "$msg (MEM_CHECK=0 starts anyway)"; fi
fi

step 3 "Launch: container $CONTAINER_NAME"
log "tensorfold-nemochonk serve $MODEL_ARG --name $SERVED_NAME --host $HOST --port $PORT ${SERVE_ARGS[*]} ${USER_ARGS[*]}"
here_cmd=(docker run -d --name "$CONTAINER_NAME"
          --gpus all --ipc=host --network host
          --ulimit memlock=-1 --ulimit stack=67108864
          "${ENV_ARGS[@]}" "${KEY_ARGS[@]}"
          -v "$HF_CACHE":/root/.cache/huggingface:ro
          -v "$KERNEL_CACHE/$KCACHE":/cache
          "$IMAGE"
          serve "$MODEL_ARG" --name "$SERVED_NAME" --host "$HOST" --port "$PORT"
          "${SERVE_ARGS[@]}" "${USER_ARGS[@]}")
if (( DRY )); then
  printf '[dry-run]\n  %s\n' "$(printf '%q ' "${here_cmd[@]}" | sed 's/ $//')"
  exit 0
fi
"${here_cmd[@]}" >/dev/null

if [[ "${FOREGROUND:-0}" == 1 ]]; then
  trap './stop.sh; exit 130' INT TERM
  docker logs -f "$CONTAINER_NAME" || true
  exit "$(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME" 2>/dev/null || echo 1)"
fi

step 4 "Loading: ~$WEIGHTS_GIB GiB of weights (LBF11 BF16 + native MXFP4${DRAFTS:+ + $DRAFTS})"
NOISE='^\s*$|^=+$|^== PyTorch ==|^NVIDIA Release|Copyright|All rights reserved|PyTorch Version|Various files include|NOTE: CUDA Forward|Using CUDA|cuda-compatibility|Container image|^\[tensorfold\] [^ ]+ "GET /(health|v1/models|models|metrics|stats|slots)[ ?]'
docker logs -f "$CONTAINER_NAME" > >(grep --line-buffered -v -E "$NOISE" | sed -u "s/^/  ${D}│${R} /") 2>&1 &
LOGS_PID=$!
trap 'kill $LOGS_PID 2>/dev/null || true' EXIT
loaded_gib() {
  local pids
  pids=$(docker top "$CONTAINER_NAME" -eo pid 2>/dev/null | tail -n +2 | paste -sd'|')
  [[ -n "$pids" ]] || { echo 0; return; }
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null |
    awk -F', *' -v re="^($pids)$" '$1 ~ re { s += $2 } END { printf "%.1f", s / 1024 }'
}
fail() {
  kill $LOGS_PID 2>/dev/null || true
  sleep 0.5
  printf '\n%s── last server log lines ──%s\n' "$D" "$R"
  docker logs --tail 40 "$CONTAINER_NAME" 2>&1 | sed 's/^/  │ /'
  die "$1"
}
start=$SECONDS
next_beat=15
until curl -sf --max-time 5 "$URL/health" >/dev/null 2>&1; do
  running || fail "the server exited (code $(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME")) before it was ready"
  (( SECONDS - start < WAIT_TIMEOUT )) || fail "not ready after ${WAIT_TIMEOUT}s; it is still running: docker logs -f $CONTAINER_NAME"
  a=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
  if (( a < MEM_FLOOR_GIB )); then
    docker stop -t 5 "$CONTAINER_NAME" >/dev/null 2>&1 || true
    fail "only $a GiB memory left while loading (MEM_FLOOR_GIB $MEM_FLOOR_GIB): stopped"
  fi
  if (( SECONDS - start >= next_beat )); then
    printf '  %s⋯ %ss elapsed, %s GiB on the GPU (%s GiB free)%s\n' "$D" "$((SECONDS - start))" "$(loaded_gib)" "$a" "$R"
    next_beat=$((next_beat + 15))
  fi
  sleep 3
done
kill $LOGS_PID 2>/dev/null || true
sleep 0.3
LOADED_S=$((SECONDS - start))
log "Server answered after ${LOADED_S}s"

step 5 "Smoke test: one chat completion"
SERVED=$(served_name || echo "$SERVED_NAME")
body="{\"model\": \"$SERVED\", \"max_tokens\": 32, \"temperature\": 0, \"chat_template_kwargs\": {\"enable_thinking\": false}, \"messages\": [{\"role\": \"user\", \"content\": \"Reply with OK only.\"}]}"
if smoke=$(curl -s --max-time 180 "${CURL_AUTH[@]}" "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" |
           python3 -c 'import json,sys; r = json.load(sys.stdin); c = r["choices"][0]["message"].get("content") or ""; assert c.strip(); print(repr(c.strip()[:40]) + ",", r["usage"]["completion_tokens"], "tokens")' 2>/dev/null); then
  log "OK: $smoke"
else
  fail "the smoke test request failed; the server is still running"
fi
IP=$(hostname -I 2>/dev/null | awk '{print $1}')
[[ "$EFF_HOST" == 0.0.0.0 || "$EFF_HOST" == "::" ]] || IP="$EFF_HOST"
printf '\n%s  ✔ %s is now LIVE on port %s%s\n\n' "$G" "$SERVED" "$EFF_PORT" "$R"
cat <<EOF
    API      http://${IP:-<spark-address>}:$EFF_PORT/v1   (model: $SERVED)
    Loaded   in ${LOADED_S}s · ${avail_gb} GiB was free
    Model    $MODEL_ID @ ${rev:0:8} (bit-exact LBF11 BF16 + native MXFP4)
    Drafts   $DRAFTS$( [[ "$DRAFTS" == dflash2 ]] && printf " (%s @ %s, 100%% lossless)" "$DRAFTER_ID" "${drev:0:8}" || true)
    Window   $(arg_value --context) tokens · $(arg_value --parallel) at once · $(arg_value --prompt-cache-gib) GiB prompt cache
    Logs     docker logs -f $CONTAINER_NAME
    Restart  ./start.sh restart
    Stop     ./stop.sh

EOF
