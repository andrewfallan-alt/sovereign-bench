#!/usr/bin/env bash
# Build a fresh CUDA sm89 (Colab L4 / RTX 40xx) llama-server binary from ggml-org/llama.cpp
# with DFlash-2 support (PR #35153+) and archive it into a Drive cache directory.
#
# Usage (inside Colab L4 VM):
#   bash scripts/build_llama_sm89.sh \
#     --cache-dir /content/drive/MyDrive/SovereignAI/runtimes/llama.cpp/colab-cache \
#     [--ref master] [--arch 89] [--work-dir /content/llama.cpp]

set -euo pipefail

REF="master"
ARCH="89"
WORK_DIR="/content/llama.cpp"
CACHE_DIR="/content/drive/MyDrive/SovereignAI/runtimes/llama.cpp/colab-cache"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ref)       REF="$2"; shift 2 ;;
    --arch)      ARCH="$2"; shift 2 ;;
    --work-dir)  WORK_DIR="$2"; shift 2 ;;
    --cache-dir) CACHE_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

echo "[build] Target ref=${REF} CUDA_ARCH=sm${ARCH} work_dir=${WORK_DIR}"

if [[ -d "${WORK_DIR}/.git" ]]; then
  git -C "${WORK_DIR}" fetch --depth 1 origin "${REF}"
  git -C "${WORK_DIR}" checkout FETCH_HEAD
else
  rm -rf "${WORK_DIR}"
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${WORK_DIR}"
  if [[ "${REF}" != "master" && "${REF}" != "HEAD" ]]; then
    git -C "${WORK_DIR}" fetch --depth 1 origin "${REF}"
    git -C "${WORK_DIR}" checkout FETCH_HEAD
  fi
fi

SHORT_SHA="$(git -C "${WORK_DIR}" rev-parse --short=9 HEAD)"
COMMIT_DATE="$(git -C "${WORK_DIR}" show -s --format=%cs HEAD)"
echo "[build] Checked out llama.cpp ${SHORT_SHA} (${COMMIT_DATE})"

cmake -S "${WORK_DIR}" -B "${WORK_DIR}/build" \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="${ARCH}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF

cmake --build "${WORK_DIR}/build" --target llama-server -j"$(nproc)"

BIN_DIR="${WORK_DIR}/build/bin"
export LD_LIBRARY_PATH="${BIN_DIR}:${LD_LIBRARY_PATH:-}"

echo "[build] Verifying llama-server --version and DFlash-2 flags..."
"${BIN_DIR}/llama-server" --version
"${BIN_DIR}/llama-server" --help | grep -iE "dflash|spec-type|cache-type-k-swa" || true

if ! "${BIN_DIR}/llama-server" --help | grep -qi "dflash"; then
  echo "[build] WARNING: 'dflash' not found in llama-server --help output!" >&2
fi

if [[ -n "${CACHE_DIR}" ]]; then
  mkdir -p "${CACHE_DIR}"
  STAGE="$(mktemp -d)"
  cp -a "${BIN_DIR}/llama-server" "${STAGE}/"
  cp -a "${BIN_DIR}"/lib*.so* "${STAGE}/" 2>/dev/null || true
  cat > "${STAGE}/build_meta.json" <<EOF
{
  "repo": "ggml-org/llama.cpp",
  "commit": "${SHORT_SHA}",
  "commit_date": "${COMMIT_DATE}",
  "cuda_arch": "sm${ARCH}",
  "built_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF
  ARCHIVE="${CACHE_DIR}/llama-server-sm${ARCH}-${SHORT_SHA}.tar.gz"
  tar -czf "${ARCHIVE}" -C "${STAGE}" .
  cp -f "${ARCHIVE}" "${CACHE_DIR}/latest-sm${ARCH}.tar.gz"
  rm -rf "${STAGE}"
  echo "[build] Cached archive -> ${ARCHIVE}"
  echo "[build] Updated pointer -> ${CACHE_DIR}/latest-sm${ARCH}.tar.gz"
fi
