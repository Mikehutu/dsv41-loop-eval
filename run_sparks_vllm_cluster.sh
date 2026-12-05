#!/usr/bin/env bash
# Turnkey Full-Precision Multi-Node Launcher for Merged NVIDIA DGX Sparks (4x or 8x 128GB GB10)
#
# Supports BOTH ways DGX Sparks may be configured:
#   Case 1 — Sparks are ALREADY joined into a Ray cluster (e.g. NVIDIA's stacked-Sparks playbook):
#     ./run_sparks_vllm_cluster.sh 2-3
#     ./run_sparks_vllm_cluster.sh 4-6
#
#   Case 2 — Raw SSH-reachable Sparks (`spark1,spark2,spark3,spark4` or IPs over 200GbE QSFP / LAN):
#     ./run_sparks_vllm_cluster.sh --sparks 192.168.100.1,192.168.100.2,192.168.100.3,192.168.100.4 -- 2-3
#     ./run_sparks_vllm_cluster.sh --sparks 192.168.100.1,192.168.100.2,192.168.100.3,192.168.100.4 -- 4-6
set -euo pipefail

KIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPARKS_CSV=""
IFACE="auto"
SHARED_FS="0"
MODEL_DIR="${HF_MODEL_DIR:-$HOME/.cache/dsv41_fullres/DeepSeek-V4.1-Flash-1017}"

EVAL_ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --sparks)     SPARKS_CSV="$2"; shift 2 ;;
    --iface)      IFACE="$2"; shift 2 ;;
    --model-dir)  MODEL_DIR="$2"; shift 2 ;;
    --shared-fs)  SHARED_FS="1"; shift ;;
    --)           shift; EVAL_ARGS+=("$@"); break ;;
    *)            EVAL_ARGS+=("$1"); shift ;;
  esac
done
[ "${#EVAL_ARGS[@]}" -gt 0 ] || EVAL_ARGS=("2-3")

log() { echo "$(date '+%F %T') [sparks-vllm] $*"; }

VLLM_LOOP_SRC="$KIT_DIR/vllm_loop"
[ -d "$VLLM_LOOP_SRC" ] || VLLM_LOOP_SRC="$(cd "$KIT_DIR/../../vllm_loop" 2>/dev/null && pwd || true)"
[ -d "$VLLM_LOOP_SRC" ] || { echo "FATAL: vllm_loop plugin directory not found!" >&2; exit 2; }

# Node setup script: installs/reuses vLLM + Ray (aarch64 cu130 aware), assembles CUDA_HOME >= 12.9
# with unversioned libcudart.so for FlashInfer/DeepGEMM SM120/SM121 JIT, and installs dsv41_loop!
read -r -d '' NODE_SETUP_SH <<'EOS' || true
set -euo pipefail
KIT_DIR="$1"
VLLM_LOOP_SRC="$2"
PREFER_EXISTING_RAY="${3:-0}"

export PATH="/usr/local/cuda/bin:$HOME/.local/bin:$PATH"

# If joining an ALREADY-running Ray cluster, install dsv41_loop into the SAME Python env running `ray`!
if [ "$PREFER_EXISTING_RAY" = "1" ] && command -v ray >/dev/null 2>&1; then
  RAY_PY="$(head -n 1 "$(command -v ray)" | sed 's/^#!//' | awk '{print $1}')"
  if [ -x "$RAY_PY" ]; then
    "$RAY_PY" -m pip install -q --no-deps -e "$VLLM_LOOP_SRC" || uv pip install -q --python "$RAY_PY" --no-deps -e "$VLLM_LOOP_SRC"
    VENV_DIR="$(cd "$(dirname "$RAY_PY")/.." && pwd)"
    echo "$VENV_DIR" > "$KIT_DIR/.active_venv"
  fi
fi

if [ ! -f "$KIT_DIR/.active_venv" ]; then
  VENV="$KIT_DIR/.venv"
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
    export PATH="$HOME/.local/bin:$PATH"
  fi
  [ -x "$VENV/bin/python" ] || uv venv -q -p 3.12 "$VENV"
  . "$VENV/bin/activate"
  if ! python -c "import vllm, ray" >/dev/null 2>&1; then
    ARCH="$(uname -m)"
    if [ "$ARCH" = "aarch64" ]; then
      uv pip install -q --prerelease=allow \
        "vllm" "ray[default]" "huggingface_hub[hf_xet]" pytest safetensors \
        --extra-index-url https://wheels.vllm.ai/nightly/cu130 \
        --extra-index-url https://download.pytorch.org/whl/cu130 \
      || uv pip install -q --prerelease=allow \
        "vllm" "ray[default]" "huggingface_hub[hf_xet]" pytest safetensors \
        --extra-index-url https://wheels.vllm.ai/nightly
    else
      uv pip install -q --prerelease=allow \
        "vllm" "ray[default]" "huggingface_hub[hf_xet]" pytest safetensors \
        --extra-index-url https://wheels.vllm.ai/nightly
    fi
    uv pip install -q --prerelease=allow "flashinfer-cubin" --extra-index-url https://wheels.vllm.ai/nightly 2>/dev/null || true
  fi
  if ! nvcc --version 2>/dev/null | grep -qE 'release (12\.9|1[3-9]\.)'; then
    uv pip install -q "nvidia-cuda-nvcc>=12.9" "nvidia-cuda-runtime>=12.9" "nvidia-cuda-cccl>=13.0" 2>/dev/null \
      || uv pip install -q "nvidia-cuda-nvcc-cu12>=12.9" "nvidia-cuda-runtime-cu12>=12.9" 2>/dev/null || true
  fi
  uv pip install -q --no-deps -e "$VLLM_LOOP_SRC"
  echo "$VENV" > "$KIT_DIR/.active_venv"
fi

ACTIVE_VENV="$(cat "$KIT_DIR/.active_venv")"
PY="$ACTIVE_VENV/bin/python"

# Assemble clean CUDA_HOME (with nvcc >= 12.9 & unversioned libcudart.so) if /usr/local/cuda lacks either
if [ -x /usr/local/cuda/bin/nvcc ] && /usr/local/cuda/bin/nvcc --version | grep -qE 'release (12\.9|1[3-9]\.)' \
  && { [ -e /usr/local/cuda/lib64/libcudart.so ] || [ -e /usr/local/cuda/targets/sbsa-linux/lib/libcudart.so ]; }; then
  echo "/usr/local/cuda" > "$KIT_DIR/.cuda_home"
else
  "$PY" - "$KIT_DIR/.cuda_home_dir" <<'PYC'
import pathlib, shutil, site, subprocess, sys
ch = pathlib.Path(sys.argv[1])
if ch.exists(): shutil.rmtree(ch)
for s in ("bin", "include", "lib64"): (ch / s).mkdir(parents=True, exist_ok=True)
(ch / "lib").symlink_to("lib64")
roots, nvcc_roots = [], []
for sp in site.getsitepackages():
    nv = pathlib.Path(sp) / "nvidia"
    if not nv.is_dir(): continue
    for nb in sorted(nv.rglob("bin/nvcc"), reverse=True): nvcc_roots.append(nb.parent.parent)
    for d in sorted(nv.iterdir()):
        if d.is_dir():
            roots.append(d)
            for sub in sorted(d.iterdir()):
                if sub.is_dir() and sub.name not in ("bin", "include", "lib", "lib64", "nvvm", "share"):
                    roots.append(sub)
def merge(src, dst, copy_files=False):
    if not src.is_dir(): return
    for it in src.rglob("*"):
        t = dst / it.relative_to(src)
        if it.is_dir(): t.mkdir(parents=True, exist_ok=True)
        elif not t.exists() and not t.is_symlink():
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(it, t) if (copy_files and not it.is_symlink()) else t.symlink_to(it.resolve())
for r in nvcc_roots + [x for x in roots if x not in nvcc_roots]:
    merge(r / "bin", ch / "bin", copy_files=True)
    if (r / "nvvm").is_dir() and not (ch / "nvvm").exists(): (ch / "nvvm").symlink_to((r / "nvvm").resolve())
    merge(r / "include", ch / "include")
    merge(r / "lib", ch / "lib64")
    merge(r / "lib64", ch / "lib64")
sys_cuda = pathlib.Path("/usr/local/cuda")
if not (ch / "bin/nvcc").exists() and (sys_cuda / "bin/nvcc").exists():
    merge(sys_cuda / "bin", ch / "bin", copy_files=True)
    if (sys_cuda / "nvvm").is_dir() and not (ch / "nvvm").exists(): (ch / "nvvm").symlink_to((sys_cuda / "nvvm").resolve())
    merge(sys_cuda / "include", ch / "include")
    merge(sys_cuda / "targets/sbsa-linux/include", ch / "include")
    merge(sys_cuda / "lib64", ch / "lib64")
    merge(sys_cuda / "targets/sbsa-linux/lib", ch / "lib64")
for hdr in ("cuda.h", "cudaProfiler.h"):
    for inc in (sys_cuda / "include", sys_cuda / "targets/sbsa-linux/include"):
        if (inc / hdr).is_file() and not (ch / "include" / hdr).exists():
            (ch / "include" / hdr).symlink_to((inc / hdr).resolve())
for st_dir in (sys_cuda / "lib64/stubs", sys_cuda / "targets/sbsa-linux/lib/stubs"):
    if st_dir.is_dir() and not (ch / "lib64/stubs").exists():
        (ch / "lib64/stubs").symlink_to(st_dir.resolve())
for sp in site.getsitepackages():
    tlib = pathlib.Path(sp) / "torch/lib"
    if tlib.is_dir():
        for f in tlib.glob("libcudart.so*"):
            if not (ch / "lib64" / f.name).exists(): (ch / "lib64" / f.name).symlink_to(f.resolve())
for so_ver in sorted((ch / "lib64").glob("lib*.so.*")):
    bl = ch / "lib64" / (so_ver.name.split(".so.")[0] + ".so")
    if not bl.exists() and not bl.is_symlink(): bl.symlink_to(so_ver.name)
PYC
  echo "$KIT_DIR/.cuda_home_dir" > "$KIT_DIR/.cuda_home"
fi

# Quick plugin entry-point verification
"$PY" -c 'import importlib.metadata, vllm.models.deepseek_v41.nvidia.model; assert any(e.name=="dsv41_loop" for e in importlib.metadata.entry_points(group="vllm.general_plugins"))'
EOS

detect_fast_iface() {
  if [ "$IFACE" != "auto" ]; then echo "$IFACE"; return 0; fi
  python3 - <<'PY'
import glob, subprocess
best = ("", -1)
for p in glob.glob("/sys/class/net/*/speed"):
    nic = p.split("/")[4]
    if nic == "lo" or nic.startswith(("docker", "veth", "br-", "virbr", "tailscale")):
        continue
    try:
        st = open(f"/sys/class/net/{nic}/operstate").read().strip()
        sp = int(open(p).read().strip())
        if st == "up" and sp > best[1]:
            best = (nic, sp)
    except Exception:
        pass
if best[0]:
    print(best[0])
else:
    out = subprocess.check_output(["ip", "route", "get", "1.1.1.1"], text=True).split()
    print(out[out.index("dev") + 1] if "dev" in out else "eth0")
PY
}

resolve_ipv4() {
  python3 - "$1" <<'PY'
import socket, sys
print(socket.gethostbyname(sys.argv[1]))
PY
}

FAST_NIC="$(detect_fast_iface)"
export NCCL_SOCKET_IFNAME="$FAST_NIC"
export GLOO_SOCKET_IFNAME="$FAST_NIC"
export TP_SOCKET_IFNAME="$FAST_NIC"
log "Selected high-speed interconnect interface: $FAST_NIC"

if [ -n "$SPARKS_CSV" ]; then
  IFS=',' read -r -a NODES <<< "$SPARKS_CSV"
  [ "${#NODES[@]}" -ge 4 ] || {
    echo "FATAL: Full-Precision DeepSeek-V4.1 (476 GB) needs >= 4 merged DGX Sparks (got ${#NODES[@]})." >&2
    exit 2
  }
  # run_friend_eval uses one TP rank per Spark unless --tp is forwarded. The dsv41_loop plugin only works at TP 1, 2, 4
  # or 8; any other size fails at bind time, i.e. after the 476 GB download and sync below.
  SPARK_TP="${#NODES[@]}"
  for ((i = 0; i + 1 < ${#EVAL_ARGS[@]}; i++)); do
    if [ "${EVAL_ARGS[$i]}" = "--tp" ] && [ "${EVAL_ARGS[$((i + 1))]}" != "auto" ]; then
      SPARK_TP="${EVAL_ARGS[$((i + 1))]}"
    fi
  done
  case "$SPARK_TP" in
    1|2|4|8) ;;
    *)
      echo "FATAL: tensor-parallel size $SPARK_TP is not supported: the dsv41_loop plugin only works at TP 1, 2, 4 or 8." >&2
      echo "       Use 4 or 8 Sparks, or forward an explicit size, e.g. '--sparks <${#NODES[@]} hosts> -- 2-3 --tp 4'." >&2
      exit 2
      ;;
  esac
  HEAD_HOST="${NODES[0]}"
  HEAD_IP="$(resolve_ipv4 "$HEAD_HOST")"
  log "Bootstrapping ${#NODES[@]}-Spark cluster (head=$HEAD_HOST [$HEAD_IP], workers=${NODES[*]:1})..."
  rm -f "$KIT_DIR/.active_venv"
  bash -c "$NODE_SETUP_SH" _ "$KIT_DIR" "$VLLM_LOOP_SRC" "0"

  ACTIVE_VENV="$(cat "$KIT_DIR/.active_venv")"
  CUDA_HOME_PATH="$(cat "$KIT_DIR/.cuda_home")"

  for w in "${NODES[@]:1}"; do
    log "Syncing kit + installing vLLM & dsv41_loop plugin on Spark worker $w..."
    if [ "$SHARED_FS" != "1" ]; then
      ssh -o BatchMode=yes "$w" "mkdir -p '$KIT_DIR'"
      rsync -rlDz --exclude 'results' --exclude '.venv' --exclude '.cuda_home_dir' "$KIT_DIR/" "$w:$KIT_DIR/"
      if [ "$VLLM_LOOP_SRC" != "$KIT_DIR/vllm_loop" ]; then
        ssh -o BatchMode=yes "$w" "mkdir -p '$VLLM_LOOP_SRC'"
        rsync -rlDz "$VLLM_LOOP_SRC/" "$w:$VLLM_LOOP_SRC/"
      fi
    fi
    ssh -o BatchMode=yes "$w" "rm -f '$KIT_DIR/.active_venv'; bash -s -- '$KIT_DIR' '$VLLM_LOOP_SRC' '0'" <<< "$NODE_SETUP_SH"
  done

  # Download 476 GB model ONCE on head Spark (avoids HF HTTP 429 rate limits!), then fast-sync over 200GbE QSFP!
  log "Ensuring Full-Precision model ($MODEL_DIR) is downloaded on head Spark..."
  mkdir -p "$MODEL_DIR"
  "$ACTIVE_VENV/bin/python" - "$MODEL_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download("deepseek-ai/DeepSeek-V4.1-Flash-1017", local_dir=sys.argv[1], max_workers=12)
PY
  if [ "$SHARED_FS" != "1" ]; then
    for w in "${NODES[@]:1}"; do
      log "Syncing $MODEL_DIR -> Spark worker $w over high-speed LAN..."
      ssh -o BatchMode=yes "$w" "mkdir -p '$MODEL_DIR'"
      rsync -rlW --inplace --info=progress2 "$MODEL_DIR/" "$w:$MODEL_DIR/"
    done
  fi

  log "Starting Ray head on $HEAD_IP:6379 and joining ${#NODES[@]} Sparks..."
  "$ACTIVE_VENV/bin/ray" stop --force >/dev/null 2>&1 || true
  CUDA_HOME="$CUDA_HOME_PATH" CUDA_PATH="$CUDA_HOME_PATH" \
  PATH="$CUDA_HOME_PATH/bin:$ACTIVE_VENV/bin:$PATH" \
  LIBRARY_PATH="$CUDA_HOME_PATH/lib64:$CUDA_HOME_PATH/targets/sbsa-linux/lib:${LIBRARY_PATH:-}" \
  LD_LIBRARY_PATH="$CUDA_HOME_PATH/lib64:$CUDA_HOME_PATH/targets/sbsa-linux/lib:${LD_LIBRARY_PATH:-}" \
  NCCL_SOCKET_IFNAME="$FAST_NIC" GLOO_SOCKET_IFNAME="$FAST_NIC" TP_SOCKET_IFNAME="$FAST_NIC" \
    "$ACTIVE_VENV/bin/ray" start --head --node-ip-address="$HEAD_IP" --port=6379 --num-gpus=1

  for w in "${NODES[@]:1}"; do
    WIP="$(resolve_ipv4 "$w")"
    ssh -o BatchMode=yes "$w" "
      AV=\$(cat '$KIT_DIR/.active_venv'); CH=\$(cat '$KIT_DIR/.cuda_home')
      export CUDA_HOME=\"\$CH\" CUDA_PATH=\"\$CH\" PATH=\"\$CH/bin:\$AV/bin:\$PATH\"
      export LIBRARY_PATH=\"\$CH/lib64:\$CH/targets/sbsa-linux/lib:\${LIBRARY_PATH:-}\"
      export LD_LIBRARY_PATH=\"\$CH/lib64:\$CH/targets/sbsa-linux/lib:\${LD_LIBRARY_PATH:-}\"
      export NCCL_SOCKET_IFNAME='$FAST_NIC' GLOO_SOCKET_IFNAME='$FAST_NIC' TP_SOCKET_IFNAME='$FAST_NIC'
      \"\$AV/bin/ray\" stop --force >/dev/null 2>&1 || true
      \"\$AV/bin/ray\" start --address='$HEAD_IP:6379' --node-ip-address='$WIP' --num-gpus=1
    "
  done
  sleep 5
  "$ACTIVE_VENV/bin/ray" status
else
  log "Setting up environment on existing Ray / multi-GPU cluster..."
  rm -f "$KIT_DIR/.active_venv"
  bash -c "$NODE_SETUP_SH" _ "$KIT_DIR" "$VLLM_LOOP_SRC" "1"
  ACTIVE_VENV="$(cat "$KIT_DIR/.active_venv")"
  CUDA_HOME_PATH="$(cat "$KIT_DIR/.cuda_home")"

  # If a multi-node Ray cluster is already running, discover remote worker IPs and sync adapters + plugin if SSH-reachable!
  if command -v ray >/dev/null 2>&1 && ray status >/dev/null 2>&1; then
    REMOTE_IPS=$("$ACTIVE_VENV/bin/python" - <<'PY' || true
import ray, socket
ray.init(address="auto", ignore_reinit_error=True, logging_level="ERROR")
local_ips = set(socket.gethostbyname_ex(socket.gethostname())[2]) | {"127.0.0.1"}
for n in ray.nodes():
    ip = n.get("NodeManagerAddress")
    if n.get("Alive") and ip and ip not in local_ips:
        print(ip)
PY
    )
    for wip in $REMOTE_IPS; do
      if ssh -o BatchMode=yes -o ConnectTimeout=5 "$wip" "test ! -d '$KIT_DIR/adapters'" 2>/dev/null; then
        log "Syncing kit & installing dsv41_loop on Ray worker $wip..."
        ssh -o BatchMode=yes "$wip" "mkdir -p '$KIT_DIR'"
        rsync -rlDz --exclude 'results' --exclude '.venv' --exclude '.cuda_home_dir' "$KIT_DIR/" "$wip:$KIT_DIR/"
        ssh -o BatchMode=yes "$wip" "bash -s -- '$KIT_DIR' '$KIT_DIR/vllm_loop' '1'" <<< "$NODE_SETUP_SH" || true
      fi
    done
  fi
fi

ACTIVE_VENV="$(cat "$KIT_DIR/.active_venv")"
CUDA_HOME_PATH="$(cat "$KIT_DIR/.cuda_home")"
export VIRTUAL_ENV="$ACTIVE_VENV"
export CUDA_HOME="$CUDA_HOME_PATH"
export CUDA_PATH="$CUDA_HOME_PATH"
export PATH="$CUDA_HOME/bin:$ACTIVE_VENV/bin:$PATH"
export LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/targets/sbsa-linux/lib:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/targets/sbsa-linux/lib:${LD_LIBRARY_PATH:-}"
export VLLM_BIN="$ACTIVE_VENV/bin/vllm"
export HF_MODEL_DIR="$MODEL_DIR"

log "Launching Full-Precision Loop x LoopCD grid via run_friend_eval: ${EVAL_ARGS[*]}"
exec "$KIT_DIR/run_friend_eval" "${EVAL_ARGS[@]}" --backend vllm
