#!/usr/bin/env bash
# One-command NVIDIA CUDA / vLLM installer & launcher for Looped DeepSeek-V4.1-Flash-1017 (v4.1 Open-Channel + CUDA Graphs).
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/jasontitus/dsv41-loop-eval/main/install_cuda.sh | bash
#
# Supported hardware (Full-Precision MXFP4 MoE + FP8 MLA KV cache + FULL_DECODE_ONLY CUDA Graphs):
#   - 4x >=94 GB GPUs (RTX PRO 6000 Blackwell 96GB, H100 NVL 94GB, H200 141GB, B200 180GB) at TP=4
#   - 8x >=80 GB GPUs (8x H100 80GB) at TP=8
#   - 4x or 8x Merged NVIDIA DGX Sparks (128GB unified LPDDR5x over 200GbE + Ray)
#
# Options (via env vars):
#   INSTALL_DIR=~/.dsv41-loop   Where adapters + vllm_loop plugin are unpacked
#   HF_MODEL_DIR=/path          Optional local directory of deepseek-ai/DeepSeek-V4.1-Flash-1017
#   TP=auto|4|8                 Tensor-parallel degree (default: auto from Ray or nvidia-smi)
#   PORT=8000                   OpenAI-compatible server port (NO_SERVE=1 to install without starting)
set -euo pipefail

if [ "$(uname -s)" = "Darwin" ]; then
  echo "ERROR: install_cuda.sh is for Linux NVIDIA CUDA / vLLM servers." >&2
  echo "       On Apple Silicon Macs, run:" >&2
  echo "       curl -fsSL https://raw.githubusercontent.com/jasontitus/dsv41-loop-eval/main/install_mac.sh | bash" >&2
  exit 1
fi

INSTALL_DIR="${INSTALL_DIR:-$HOME/.dsv41-loop}"
BIN_LINK_DIR="${BIN_LINK_DIR:-$HOME/.local/bin}"
HF_ADAPTER_REPO="${HF_ADAPTER_REPO:-sliderforthewin/Looped-DeepSeek-V4.1-Flash}"

# 1. Locate active Python + vLLM environment
if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
  PY="$VIRTUAL_ENV/bin/python"
  VLLM_BIN="${VLLM_BIN:-$VIRTUAL_ENV/bin/vllm}"
elif command -v vllm >/dev/null 2>&1; then
  VLLM_BIN="$(command -v vllm)"
  PY="$(head -n1 "$VLLM_BIN" | sed 's/^#!//; s/^\/usr\/bin\/env //')"
  command -v "$PY" >/dev/null 2>&1 || PY="$(command -v python3)"
else
  echo "ERROR: 'vllm' not found in PATH or active VIRTUAL_ENV." >&2
  echo "       DeepSeek-V4.1 requires vLLM >= 0.34.1rc1 (nightly wheel with deepseek_v41 support):" >&2
  echo "         uv venv ~/.venv-vllm --python 3.12 && source ~/.venv-vllm/bin/activate" >&2
  echo "         uv pip install --pre vllm --extra-index-url https://wheels.vllm.ai/nightly \"huggingface_hub[hf_xet]\"" >&2
  echo "       Then re-run this installer!" >&2
  exit 1
fi

if ! "$PY" -c "import vllm.models.deepseek_v41.nvidia.model" >/dev/null 2>&1; then
  echo "ERROR: Installed vLLM ($("$PY" -c 'import vllm; print(vllm.__version__)' 2>/dev/null || echo unknown)) does not include vllm.models.deepseek_v41." >&2
  echo "       Upgrade to vLLM >= 0.34.1rc1 / nightly:" >&2
  echo "         uv pip install --upgrade --pre vllm --extra-index-url https://wheels.vllm.ai/nightly" >&2
  exit 1
fi

# 2. Detect GPU count, per-GPU VRAM, and Ray cluster status
TP="${TP:-auto}"
if command -v ray >/dev/null 2>&1 && ray status >/dev/null 2>&1; then
  if [ "$TP" = "auto" ]; then
    TP=$(ray status 2>/dev/null | awk '/GPU/ {split($1,a,"/"); print int(a[2]); exit}')
    [ -z "${TP:-}" ] || [ "$TP" -lt 1 ] && TP=4
  fi
elif [ "$TP" = "auto" ]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    TP=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')
  else
    TP=4
  fi
fi

# The dsv41_loop plugin shards its LoRA groups only at TP 1, 2, 4 or 8. Any other size fails at bind time, after the model has loaded.
case "$TP" in
  1|2|4|8) ;;
  *)
    echo "ERROR: Tensor-parallel size TP=$TP is not supported: the dsv41_loop plugin only works at TP=1, 2, 4 or 8." >&2
    echo "       Re-run with TP set to a supported size no larger than your GPU count, e.g. TP=4 or TP=8." >&2
    exit 1
    ;;
esac

if command -v nvidia-smi >/dev/null 2>&1; then
  VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || echo 96000)
  if [ "${TP:-4}" -le 4 ] && [ "${VRAM_MIB:-96000}" -gt 0 ] && [ "${VRAM_MIB:-96000}" -lt 88000 ] && [ "${FORCE_TP:-0}" != "1" ]; then
    echo "ERROR: Detected ${TP}x $((VRAM_MIB / 1024)) GiB GPUs. At TP=4, DeepSeek-V4.1 requires >= 94 GB/GPU" >&2
    echo "       (4x RTX PRO 6000 96GB, 4x H100 NVL 94GB, 4x H200 141GB, or 4x 128GB DGX Sparks)." >&2
    echo "       4x 80GB H100 OOMs by ~240 MiB on Hopper MXFP8->BF16 load; use 8x 80GB (TP=8) instead!" >&2
    exit 1
  fi
fi

mkdir -p "$INSTALL_DIR" "$BIN_LINK_DIR"
REPO_DIR="$INSTALL_DIR/Looped-DeepSeek-V4.1-Flash"

# 3. Download lightweight v4.1 + R5-A adapters + CUDA-Graph vllm_loop plugin directly from Hugging Face
echo "[dsv41-cuda] Syncing $HF_ADAPTER_REPO to $REPO_DIR..."
"$PY" - "$HF_ADAPTER_REPO" "$REPO_DIR" <<'PYHF'
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2])
PYHF

# 4. Install dsv41_loop entry-point plugin into the active vLLM Python environment without touching torch/vllm
echo "[dsv41-cuda] Registering zero-fork dsv41_loop plugin in $PY..."
if command -v uv >/dev/null 2>&1 && [ -n "${VIRTUAL_ENV:-}" ]; then
  uv pip install --python "$PY" --no-deps -e "$REPO_DIR/vllm_loop"
else
  "$PY" -m pip install --no-build-isolation --no-deps -e "$REPO_DIR/vllm_loop"
fi
"$PY" -c "import dsv41_loop.plugin; print('[dsv41-cuda] Verified dsv41_loop plugin import OK')"

# 5. Resolve existing base model in HF cache if present (0 GB re-downloaded!)
MODEL_TARGET="${HF_MODEL_DIR:-deepseek-ai/DeepSeek-V4.1-Flash-1017}"
for snap in "${HF_HOME:-$HOME/.cache/huggingface}/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots"/*; do
  if [ -d "$snap" ] && [ -f "$snap/config.json" ] && [ -z "${HF_MODEL_DIR:-}" ]; then
    echo "[dsv41-cuda] Found cached DeepSeek-V4.1-Flash-1017 snapshot at $snap (0 GB re-downloaded!)"
    break
  fi
done

# 6. Auto-select Engram cpu_offload vs disk_offload based on host RAM (47.2 GiB/rank = 188.8 GiB at TP=4)
HOST_RAM_GIB=$(awk '/MemTotal:/ {print int($2/1048576)}' /proc/meminfo 2>/dev/null || echo 512)
if [ "${HOST_RAM_GIB:-512}" -lt 230 ] && [ "${TP:-4}" -lt 8 ]; then
  DEFAULT_ENGRAM='{"disk_offload":true}'
  DEFAULT_UTIL="0.82"
else
  DEFAULT_ENGRAM='{"cpu_offload":true}'
  DEFAULT_UTIL="0.92"
fi

# 7. Write reusable `dsv41-vllm-serve` launcher with CUDA_HOME + libcudart.so JIT shim, FULL_DECODE_ONLY CUDA Graphs & Ray forwarding
LAUNCHER="$BIN_LINK_DIR/dsv41-vllm-serve"
cat > "$LAUNCHER" <<EOF
#!/usr/bin/env bash
set -euo pipefail

# Ensure nvcc >= 12.9 and unversioned libcudart.so are visible for FlashInfer SM120 / SM90 / DeepGEMM JIT
for cdir in "\${CUDA_HOME:-}" /usr/local/cuda-13.0 /usr/local/cuda-12.9 /usr/local/cuda-12.8 /usr/local/cuda; do
  if [ -n "\$cdir" ] && [ -x "\$cdir/bin/nvcc" ]; then
    export CUDA_HOME="\$cdir"
    export PATH="\$cdir/bin:\$PATH"
    break
  fi
done
if [ -n "\${CUDA_HOME:-}" ] && [ ! -e "\$CUDA_HOME/lib64/libcudart.so" ]; then
  for cand in "\$CUDA_HOME/lib64"/libcudart.so.*; do
    if [ -e "\$cand" ]; then
      SHIM_LIB="$INSTALL_DIR/cuda_lib_shim"
      mkdir -p "\$SHIM_LIB"
      ln -sf "\$cand" "\$SHIM_LIB/libcudart.so"
      export LIBRARY_PATH="\$SHIM_LIB:\${LIBRARY_PATH:-}"
      export LD_LIBRARY_PATH="\$SHIM_LIB:\${LD_LIBRARY_PATH:-}"
      break
    fi
  done
fi

export VLLM_ENGINE_READY_TIMEOUT_S="\${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"
export VLLM_USE_RUST_FRONTEND=1
# IMPORTANT: Do NOT set expandable_segments:True — PyTorch CUDAGraph capture requires standard CUDA caching allocator!
unset PYTORCH_CUDA_ALLOC_CONF
export VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY="DSV41_LOOP_,CUDA_,NCCL_,GLOO_,TP_,TORCH_,FLASHINFER_"
export VLLM_RAY_EXTRA_ENV_VARS_TO_COPY="DSV41_LOOP_DIR,DSV41_LOOP_DEPTH,DSV41_LOOP_ZERO,DSV41_LOOP_CD_OMEGA,DSV41_LOOP_CD_REF,DSV41_LOOP_ANCHOR_ONLY,DSV41_LOOP_CONTROL_T1,DSV41_LOOP_DISABLE_LORA,CUDA_HOME,CUDA_PATH,LIBRARY_PATH,LD_LIBRARY_PATH,PATH"

# Precedence: DSV41_LOOP_* already exported in the shell > LOOP_* given to this launcher > installer default.
export DSV41_LOOP_DIR="\${DSV41_LOOP_DIR:-\${LOOP_CKPT:-$REPO_DIR}}"
export DSV41_LOOP_DEPTH="\${DSV41_LOOP_DEPTH:-\${LOOP_DEPTH:-3}}"
export DSV41_LOOP_CD_OMEGA="\${DSV41_LOOP_CD_OMEGA:-\${LOOP_CD_OMEGA:-0.3}}"
export DSV41_LOOP_CD_REF="\${DSV41_LOOP_CD_REF:-\${LOOP_CD_REF:-prev}}"
# Ablation flags are read by the plugin straight from the environment; say so when one is inherited from the shell.
for abl in DSV41_LOOP_CONTROL_T1 DSV41_LOOP_ANCHOR_ONLY; do
  if [ -n "\${!abl:-}" ] && [ "\${!abl}" != "0" ]; then
    echo "[dsv41-vllm-serve] WARNING: \$abl=\${!abl} is set in this shell and will be passed to the server." >&2
    echo "[dsv41-vllm-serve] WARNING: that is an ablation arm, not the normal looped model; 'unset \$abl' unless intended." >&2
  fi
done

MODEL="\${HF_MODEL_DIR:-$MODEL_TARGET}"
PORT="\${PORT:-8000}"
TP_SIZE="\${TP:-$TP}"
# Only the looped arms bind adapter weights; a stock serve (depth 1, no control arm) is not restricted.
if [ "\$DSV41_LOOP_DEPTH" != "1" ] || { [ -n "\${DSV41_LOOP_CONTROL_T1:-}" ] && [ "\$DSV41_LOOP_CONTROL_T1" != "0" ]; }; then
  case "\$TP_SIZE" in
    1|2|4|8) ;;
    *)
      echo "[dsv41-vllm-serve] ERROR: TP=\$TP_SIZE is not supported: the dsv41_loop plugin only works at tensor-parallel size 1, 2, 4 or 8." >&2
      exit 2
      ;;
  esac
fi
# JSON defaults live in single-quoted variables: a literal {...} inside \${VAR:-...} ends the expansion at its first }
DEFAULT_ENGRAM='$DEFAULT_ENGRAM'
DEFAULT_COMP_CFG='{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'
ENGRAM="\${ENGRAM_CONFIG:-\$DEFAULT_ENGRAM}"
UTIL="\${GPU_UTIL:-$DEFAULT_UTIL}"
CTX="\${MAX_MODEL_LEN:-69632}"
COMP_CFG="\${COMPILATION_CONFIG:-\$DEFAULT_COMP_CFG}"

EXTRA_ARGS=()
if command -v ray >/dev/null 2>&1 && ray status >/dev/null 2>&1; then
  EXTRA_ARGS+=(--distributed-executor-backend ray)
fi
if "$VLLM_BIN" serve --help 2>&1 | grep -q -- '--language-model-only'; then
  EXTRA_ARGS+=(--language-model-only)
fi

echo "[dsv41-vllm-serve] Serving Looped DeepSeek-V4.1-Flash-1017 (CUDA Graphs ON) on http://0.0.0.0:\$PORT/v1"
echo "  model=\$MODEL | adapter=\$(basename "\$DSV41_LOOP_DIR") | depth=\$DSV41_LOOP_DEPTH | omega=\$DSV41_LOOP_CD_OMEGA | TP=\$TP_SIZE | engram=\$ENGRAM"
echo "  effective loop env: DSV41_LOOP_DIR=\$DSV41_LOOP_DIR DSV41_LOOP_DEPTH=\$DSV41_LOOP_DEPTH DSV41_LOOP_CD_OMEGA=\$DSV41_LOOP_CD_OMEGA DSV41_LOOP_CD_REF=\$DSV41_LOOP_CD_REF"
exec "$VLLM_BIN" serve "\$MODEL" \\
  --served-model-name "deepseek-v41-flash-1017" \\
  --host "\${HOST:-0.0.0.0}" --port "\$PORT" \\
  --tensor-parallel-size "\$TP_SIZE" \\
  "\${EXTRA_ARGS[@]}" \\
  --tokenizer-mode deepseek_v41 \\
  --reasoning-parser deepseek_v41 \\
  --kv-cache-dtype fp8_ds_mla \\
  --engram-config "\$ENGRAM" \\
  --max-model-len "\$CTX" \\
  --gpu-memory-utilization "\$UTIL" \\
  --compilation-config "\$COMP_CFG" \\
  --no-swa-bounded-replay \\
  --trust-remote-code \\
  "\$@"
EOF
chmod +x "$LAUNCHER"

echo ""
echo "========================================================================"
echo " Looped DeepSeek-V4.1-Flash-1017 (vLLM + dsv41_loop CUDA Graphs) ready!"
echo "   Adapter : $REPO_DIR (v4.1 Open-Channel + checkpoints/r5a-000300)"
echo "   Plugin  : $REPO_DIR/vllm_loop (registered in $PY)"
echo "   Launcher: $LAUNCHER (TP=$TP, depth=3, omega=0.3, FULL_DECODE_ONLY)"
echo ""
echo " Start OpenAI-compatible vLLM server:"
echo "   $LAUNCHER"
echo "========================================================================"

if [ "${NO_SERVE:-0}" != "1" ]; then
  exec "$LAUNCHER" </dev/null
fi
