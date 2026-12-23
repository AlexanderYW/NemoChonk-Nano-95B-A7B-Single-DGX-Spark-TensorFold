#!/usr/bin/env bash
# Build the TensorFold v1.4.8 Docker image for DGX Spark (aarch64, CUDA SM12.1) and download the NemoChonk Nano
# target checkpoint + TensorFold DFlash2 drafter into HF_CACHE. Safe to re-run; skips steps that are already ready.
#
# Usage: scripts/prepare.sh [--rebuild] [--image-only] [--download-only]
#   --rebuild        rebuild the Docker image from scratch (--no-cache)
#   --image-only     only build the Docker image (skip HF downloads)
#   --download-only  only download the target model and DFlash2 drafter
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh

REBUILD=0
DO_IMAGE=1
DO_DOWNLOAD=1
for arg in "$@"; do
  case "$arg" in
    --rebuild)       REBUILD=1 ;;
    --image-only)    DO_DOWNLOAD=0 ;;
    --download-only) DO_IMAGE=0 ;;
    -h|--help)       awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    *)               die "unknown option: $arg" ;;
  esac
done

mkdir -p "$STATE_DIR" "$KERNEL_CACHE" "$HF_CACHE"

free_gb() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc '0-9'; }

if (( DO_IMAGE )); then
  command -v docker >/dev/null || die "docker is not installed"
  avail=$(free_gb /)
  if [[ -n "$avail" && "$avail" -lt "$IMAGE_FREE_GB" ]]; then
    warn "only ${avail} GB free on / (image adds ~1 GB over $BASE_IMAGE)"
  fi

  want_hash=$(image_hash)
  have_hash=$(docker image inspect -f '{{index .Config.Labels "tf.hash"}}' "$IMAGE" 2>/dev/null || true)
  if (( ! REBUILD )) && [[ "$have_hash" == "$want_hash" ]]; then
    log "Image $IMAGE already up to date (tf.hash=$want_hash)"
  else
    log "Building $IMAGE from TensorFold (${TF_REF:0:7}) with Zig $ZIG_VERSION + nvcc (sm_$TF_SM)..."
    build_dir=$(mktemp -d)
    trap 'rm -rf "$build_dir"' EXIT
    mkdir -p "$build_dir/patches"
    cp -a patches/*.patch "$build_dir/patches/" 2>/dev/null || true
    cat > "$build_dir/Dockerfile" <<'DOCKERFILE'
ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:26.07-py3
FROM ${BASE_IMAGE} AS builder

ARG TF_REPO
ARG TF_REF
ARG ZIG_VERSION
ARG ZIG_SHA256
ARG TF_SM
ARG TF_RELEASE_URL
ARG TF_RELEASE_AARCH64_SHA256

RUN set -eux; \
    apt-get update -qq && \
    apt-get install -y --no-install-recommends ca-certificates curl git xz-utils && \
    rm -rf /var/lib/apt/lists/*; \
    curl -fsSL "https://ziglang.org/download/${ZIG_VERSION}/zig-aarch64-linux-${ZIG_VERSION}.tar.xz" -o /tmp/zig.tar.xz; \
    echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c -; \
    mkdir -p /opt/zig; \
    tar -xJf /tmp/zig.tar.xz --strip-components=1 -C /opt/zig; \
    rm -f /tmp/zig.tar.xz; \
    mkdir -p /tensorfold && cd /tensorfold; \
    git init -q && git remote add origin "$TF_REPO"; \
    git fetch --depth 1 origin "$TF_REF"; \
    git checkout -q --detach FETCH_HEAD

RUN set -eux; \
    curl -fsSL "$TF_RELEASE_URL" -o /tmp/tf.tar.gz; \
    echo "${TF_RELEASE_AARCH64_SHA256}  /tmp/tf.tar.gz" | sha256sum -c -; \
    mkdir -p /tmp/tf-rel /opt/tensorfold/native/lib /opt/tensorfold/share/doc/tensorfold; \
    tar -xzf /tmp/tf.tar.gz --strip-components=1 -C /tmp/tf-rel; \
    cp -a /tmp/tf-rel/lib/libtfgrammar.so /opt/tensorfold/native/lib/; \
    cp -a /tmp/tf-rel/LICENSE /tmp/tf-rel/NOTICE /tmp/tf-rel/THIRD_PARTY_NOTICES.md \
          /tmp/tf-rel/LICENSES /opt/tensorfold/share/doc/tensorfold/ 2>/dev/null || true; \
    rm -rf /tmp/tf.tar.gz /tmp/tf-rel

COPY patches/ /tmp/patches/
RUN set -eux; \
    cd /tensorfold; \
    for p in /tmp/patches/*.patch; do \
      [ -f "$p" ] && git apply "$p"; \
    done; \
    /opt/zig/zig build nemochonk-cuda-serve \
      -Dnemochonk-nvcc=/usr/local/cuda/bin/nvcc \
      -Dnemochonk-sm="${TF_SM}" \
      -Doptimize=fast \
      --prefix /opt/tensorfold/native

FROM ${BASE_IMAGE} AS codecs
RUN set -eux; \
    apt-get update -qq && \
    apt-get install -y --no-install-recommends ca-certificates curl cmake ninja-build gcc g++ && \
    rm -rf /var/lib/apt/lists/*; \
    mkdir -p /tmp/codecs /opt/codecs/lib; \
    curl -fsSL "https://github.com/webmproject/libwebp/archive/refs/tags/v1.6.0.tar.gz" | tar -xz -C /tmp/codecs; \
    cmake -S /tmp/codecs/libwebp-1.6.0 -B /tmp/codecs/build-webp -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_SHARED_LIBS=ON \
      -DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF \
      -DWEBP_BUILD_GIF2WEBP=OFF -DWEBP_BUILD_IMG2WEBP=OFF -DWEBP_BUILD_VWEBP=OFF \
      -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_LIBWEBPMUX=OFF -DWEBP_BUILD_WEBPMUX=OFF \
      -DWEBP_BUILD_EXTRAS=OFF -DWEBP_BUILD_LIBWEBPDECODER=ON; \
    cmake --build /tmp/codecs/build-webp --target webpdecoder; \
    cp -a /tmp/codecs/build-webp/libwebpdecoder.so* /opt/codecs/lib/; \
    curl -fsSL "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.1.4.1/libjpeg-turbo-3.1.4.1.tar.gz" | tar -xz -C /tmp/codecs; \
    cmake -S /tmp/codecs/libjpeg-turbo-3.1.4.1 -B /tmp/codecs/build-jpeg -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DENABLE_SHARED=ON -DENABLE_STATIC=OFF -DWITH_TURBOJPEG=ON -DWITH_TOOLS=OFF; \
    cmake --build /tmp/codecs/build-jpeg --target turbojpeg; \
    cp -a /tmp/codecs/build-jpeg/libturbojpeg.so* /opt/codecs/lib/; \
    rm -rf /tmp/codecs

FROM ${BASE_IMAGE}
ARG TF_REF
ARG TF_SM
ARG TF_HASH

COPY --from=builder /opt/tensorfold /opt/tensorfold
COPY --from=codecs /opt/codecs/lib/ /opt/tensorfold/native/lib/
RUN ln -sf /opt/tensorfold/native/bin/tensorfold-nemochonk /usr/local/bin/tensorfold-nemochonk && \
    /opt/tensorfold/native/bin/tensorfold-nemochonk --version || true

ENV LD_LIBRARY_PATH="/opt/tensorfold/native/lib:${LD_LIBRARY_PATH}" \
    CUDA_CACHE_PATH="/cache/nv" \
    TENSORFOLD_NO_UPDATE_CHECK="1"

LABEL tf.kernels="embedded" \
      tf.engine="tensorfold-nemochonk" \
      tf.ref="${TF_REF}" \
      tf.sm="${TF_SM}" \
      tf.hash="${TF_HASH}"

ENTRYPOINT ["tensorfold-nemochonk"]
DOCKERFILE
    build_args=(
      --build-arg "BASE_IMAGE=$BASE_IMAGE"
      --build-arg "TF_REPO=$TF_REPO"
      --build-arg "TF_REF=$TF_REF"
      --build-arg "ZIG_VERSION=$ZIG_VERSION"
      --build-arg "ZIG_SHA256=$ZIG_SHA256"
      --build-arg "TF_SM=$TF_SM"
      --build-arg "TF_RELEASE_URL=$TF_RELEASE_URL"
      --build-arg "TF_RELEASE_AARCH64_SHA256=$TF_RELEASE_AARCH64_SHA256"
      --build-arg "TF_HASH=$want_hash"
      -t "$IMAGE"
    )
    (( REBUILD )) && build_args+=(--no-cache)
    docker build "${build_args[@]}" "$build_dir"
    rm -rf "$build_dir"
    trap - EXIT
    log "Built $IMAGE"
  fi
fi

download_repo() {
  local repo_id=$1 rev=$2 label=$3 need_file=$4
  local sub
  sub=$(repo_sub "$repo_id" "$rev")
  if [[ -n "$rev" && -f "$HF_CACHE/$sub/$need_file" ]]; then
    log "$label already cached: $repo_id @ ${rev:0:8}"
    return 0
  fi
  if command -v hf >/dev/null; then
    log "Downloading $label ($repo_id${rev:+ @ ${rev:0:8}}) into $HF_CACHE..."
    local args=(download "$repo_id" --cache-dir "$HF_CACHE/hub")
    [[ -n "$rev" ]] && args+=(--revision "$rev")
    hf "${args[@]}"
  elif command -v python3 >/dev/null; then
    log "Downloading $label ($repo_id${rev:+ @ ${rev:0:8}}) via huggingface_hub..."
    HF_HOME="$HF_CACHE" python3 - "$repo_id" "$rev" "$HF_CACHE/hub" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2] or None, cache_dir=sys.argv[3])
PY
  else
    die "neither 'hf' CLI nor python3 huggingface_hub is available to download $repo_id"
  fi
}

if (( DO_DOWNLOAD )); then
  avail=$(free_gb "$HF_CACHE")
  model_dir="$HF_CACHE/$(model_sub)"
  model_ok=0
  if [[ -f "$model_dir/params.json" || -f "$model_dir/config.json" ]] && compgen -G "$model_dir/*.safetensors" >/dev/null; then
    model_ok=1
  fi
  drafter_ok=0; [[ -f "$HF_CACHE/$(drafter_sub)/config.json" && -f "$HF_CACHE/$(drafter_sub)/model.safetensors" ]] && drafter_ok=1

  if (( ! model_ok )) && [[ -n "$avail" && "$avail" -lt "$MIN_FREE_GB" ]]; then
    die "only ${avail} GB free on $HF_CACHE; need at least ${MIN_FREE_GB} GB for download"
  fi

  if (( ! model_ok )); then
    download_repo "$MODEL_ID" "$MODEL_REVISION" "Target model" "params.json"
  else
    log "Target model already cached: $MODEL_ID @ $(snapshot_rev | cut -c1-8)"
  fi

  if [[ "$DRAFTS" == dflash2 ]]; then
    if (( ! drafter_ok )); then
      download_repo "$DRAFTER_ID" "$DRAFTER_REVISION" "DFlash2 drafter" "model.safetensors"
    else
      log "DFlash2 drafter already cached: $DRAFTER_ID @ $(drafter_rev | cut -c1-8)"
    fi
  fi
fi

if (( DO_IMAGE && DO_DOWNLOAD )); then
  prepared_state > "$PREPARED_MARKER"
  log "Prepared state saved to $PREPARED_MARKER"
fi
