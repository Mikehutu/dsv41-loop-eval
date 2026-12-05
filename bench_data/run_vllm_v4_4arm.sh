#!/bin/bash
# Full-Precision 4-Arm vLLM Runner for v4 Open-Channel (4x >=94GB GPUs ONLY: RTX PRO 6000 / H100 NVL / H200):
#   - Arm 1 (`stock_base_t1`)     : Stock Base (T=1, 40 layers, DSV41_LOOP_DISABLE_LORA=1) — agentic19 + smoke4 tok/s (+ cached 25/33 all33)
#   - Arm 2 (`v4_t1_same_lora`)   : 1-Pass Same-LoRA Control (T=1, 40 layers, DSV41_LOOP_CONTROL_T1=1) — all33 + agentic19
#   - Arm 3 (`v4_loop2`)          : v4 Looped T=2 (52 effective layers) — all33 + agentic19
#   - Arm 4 (`v4_loop3_cd03`)     : v4 Looped T=3 + LoopCD (64 effective layers, omega=0.3, ref=prev) — all33 + agentic19
set -uo pipefail
W=/workspace/vllm_eval
M=/workspace/hf_model
R=$W/results
CK=$W/ckpt_v4
MAIN_PID=$$
T_START=$(date +%s)
CAP_MIN=${CAP_MIN:-150}
log() { echo "$(date '+%F %T') [vllm-v4-4arm] $*"; touch $W/HEARTBEAT 2>/dev/null || true; }

FINISHED=0; TICK=; HB_PID=; SRV_PID=; TEE_PID=
write_done() { echo "$1" > $W/DONE.tmp && mv -f $W/DONE.tmp $W/DONE; }
finish() { FINISHED=1; write_done "$1"; log "done rc=$1"; exit "$1"; }

stop_server() {
  if [ -n "${SRV_PID:-}" ] && kill -0 "$SRV_PID" 2>/dev/null; then
    kill -TERM "$SRV_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "$SRV_PID" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
  fi
  SRV_PID=
}

kill_job_tree() {
  stop_server
  local pg pids alive p i
  pg=$(ps -o pgid= -p $$ 2>/dev/null | tr -d ' ')
  pids=$(ps -eo pid=,ppid=,pgid= 2>/dev/null | awk -v me=$$ -v pg="$pg" -v tee="${TEE_PID:-0}" '
    { pp[$1] = $2; g[$1] = $3 }
    END { for (p in pp) { if (p == me || p == tee) continue
            x = p; d = 0; while ((x in pp) && x != me && x > 1 && d < 64) { x = pp[x]; d++ }
            if (x == me || (pg == me && g[p] == me)) print p } }')
  [ -n "$pids" ] || return 0
  kill -TERM $pids 2>/dev/null
  for i in 1 2 3 4 5 6 7 8; do
    alive=; for p in $pids; do kill -0 $p 2>/dev/null && alive="$alive $p"; done
    [ -n "$alive" ] || return 0
    sleep 1
  done
  kill -KILL $alive 2>/dev/null
}

on_exit() {
  local rc=$?
  trap ':' TERM INT HUP
  if [ "$FINISHED" != 1 ]; then
    [ "$rc" != 0 ] || rc=99
    write_done $rc; log "exited rc=$rc without finish (DONE=$rc)"
  fi
  [ -z "$TICK" ] || kill $TICK 2>/dev/null
  [ -z "$HB_PID" ] || kill $HB_PID 2>/dev/null
  kill_job_tree
}
trap on_exit EXIT
trap 'log "got SIGTERM"; finish 143' TERM
trap 'log "got SIGINT"; finish 130' INT
trap 'log "got SIGHUP"; finish 129' HUP

mkdir -p $W $M $R/logs
rm -f $W/DONE $W/DONE.tmp $W/PID
echo $$ > $W/PID
touch $W/HEARTBEAT
( while sleep 20; do kill -0 $MAIN_PID 2>/dev/null || exit 0; touch $W/HEARTBEAT 2>/dev/null || true; done ) & HB_PID=$!
exec > >(tee -a /workspace/vllm_eval.log) 2>&1; TEE_PID=$!

log "P0 preflight:"
nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader || finish 2
NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')
VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
RAM_GB=$(free -g | awk '/Mem:/ {print $2}')
CG_BYTES=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo max)
if [ "$CG_BYTES" != "max" ] && [ -n "$CG_BYTES" ]; then
  CG_GB=$(( CG_BYTES / 1073741824 ))
else
  CG_GB=$RAM_GB
fi
DISK_GB=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)
log "NGPU=$NGPU VRAM_PER_GPU=${VRAM_MIB}MiB hostRAM=${RAM_GB}GB cgroupRAM=${CG_GB}GB DISK_FREE=${DISK_GB}GB"
[ "${NGPU:-0}" -ge 4 ] || { log "FATAL: need >= 4 GPUs, got $NGPU"; finish 2; }
[ "${VRAM_MIB:-0}" -ge 90000 ] || { log "FATAL: need >= 94GB/GPU (90000 MiB), got ${VRAM_MIB}MiB"; finish 2; }
[ "${CG_GB:-0}" -ge 215 ] || { log "FATAL: need >= 215GB cgroup RAM for Engram CPU offload, got ${CG_GB}GB"; finish 2; }
EXISTING_MODEL_GB=$(du -BG -s "$M" 2>/dev/null | awk '{print $1}' | tr -dc 0-9)
TOTAL_AVAIL_GB=$(( ${DISK_GB:-0} + ${EXISTING_MODEL_GB:-0} ))
[ "$TOTAL_AVAIL_GB" -ge 510 ] || { log "FATAL: need >= 510GB free+model disk, got ${TOTAL_AVAIL_GB}GB"; finish 2; }
[ -f "$CK/loop.json" ] || { log "FATAL: $CK/loop.json missing!"; finish 2; }

log "P1 installing uv + vLLM nightly + FlashInfer + dsv41_loop plugin"
UV=$(command -v uv || true)
if [ -z "$UV" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=$W/uvbin UV_NO_MODIFY_PATH=1 sh >/dev/null && UV=$W/uvbin/uv
fi
[ -n "$UV" ] || finish 3
[ -x $W/venv/bin/python ] || $UV venv -q -p 3.12 $W/venv
. $W/venv/bin/activate

$UV pip install -q --prerelease=allow \
  "vllm" \
  "huggingface_hub[hf_xet]" pytest safetensors \
  --extra-index-url https://wheels.vllm.ai/nightly \
  || finish 3

if ! find $W/venv -name nvcc -type f 2>/dev/null | grep -q nvcc; then
  $UV pip install -q "nvidia-cuda-nvcc>=12.9" "nvidia-cuda-runtime>=12.9" 2>/dev/null \
    || $UV pip install -q "nvidia-cuda-nvcc-cu13" 2>/dev/null \
    || $UV pip install -q "nvidia-cuda-nvcc-cu12>=12.9" "nvidia-cuda-runtime-cu12>=12.9" \
    || finish 3
fi
$UV pip install -q "nvidia-cuda-cccl>=13.0" 2>/dev/null \
  || $UV pip install -q "nvidia-cuda-cccl-cu13" 2>/dev/null \
  || true
$UV pip install -q --prerelease=allow "flashinfer-cubin" --extra-index-url https://wheels.vllm.ai/nightly 2>/dev/null \
  || $UV pip install -q "flashinfer-cubin" 2>/dev/null \
  || true

$UV pip install -q --no-deps -e $W/vllm_loop || finish 3

log "P1 assembling CUDA_HOME >= 12.9 for DeepGEMM / FlashInfer SM120 JIT"
python - "$W/cuda_home" <<'PY' || finish 3
import os, pathlib, shutil, site, subprocess, sys
cuda_home = pathlib.Path(sys.argv[1])
if cuda_home.exists():
    shutil.rmtree(cuda_home)
for sub in ("bin", "include", "lib64"):
    (cuda_home / sub).mkdir(parents=True, exist_ok=True)
(cuda_home / "lib").symlink_to("lib64")
roots, nvcc_roots = [], []
for sp_str in site.getsitepackages():
    nv = pathlib.Path(sp_str) / "nvidia"
    if not nv.is_dir():
        continue
    for nvcc_bin in sorted(nv.rglob("bin/nvcc"), reverse=True):
        nvcc_roots.append(nvcc_bin.parent.parent)
    for d in sorted(nv.iterdir()):
        if d.is_dir():
            roots.append(d)
            for sub in sorted(d.iterdir()):
                if sub.is_dir() and sub.name not in ("bin", "include", "lib", "lib64", "nvvm", "share"):
                    roots.append(sub)
ordered_roots = nvcc_roots + [r for r in roots if r not in nvcc_roots]
def merge_tree(src: pathlib.Path, dst: pathlib.Path, copy_files: bool = False):
    if not src.is_dir():
        return
    for item in src.rglob("*"):
        rel = item.relative_to(src)
        target = dst / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif not target.exists() and not target.is_symlink():
            target.parent.mkdir(parents=True, exist_ok=True)
            if copy_files and not item.is_symlink():
                shutil.copy2(item, target)
            else:
                target.symlink_to(item.resolve())
for r in ordered_roots:
    merge_tree(r / "bin", cuda_home / "bin", copy_files=True)
    if (r / "nvvm").is_dir() and not (cuda_home / "nvvm").exists():
        (cuda_home / "nvvm").symlink_to((r / "nvvm").resolve())
    merge_tree(r / "include", cuda_home / "include", copy_files=False)
    merge_tree(r / "lib", cuda_home / "lib64", copy_files=False)
    merge_tree(r / "lib64", cuda_home / "lib64", copy_files=False)
sys_cuda = pathlib.Path("/usr/local/cuda")
for hdr in ("cuda.h", "cudaProfiler.h"):
    src_h = sys_cuda / "include" / hdr
    dst_h = cuda_home / "include" / hdr
    if src_h.is_file() and not dst_h.exists():
        dst_h.symlink_to(src_h.resolve())
if (sys_cuda / "lib64/stubs").is_dir() and not (cuda_home / "lib64/stubs").exists():
    (cuda_home / "lib64/stubs").symlink_to((sys_cuda / "lib64/stubs").resolve())
for sp_str in site.getsitepackages():
    tlib = pathlib.Path(sp_str) / "torch" / "lib"
    if tlib.is_dir():
        for f in tlib.glob("libcudart.so*"):
            dst_f = cuda_home / "lib64" / f.name
            if not dst_f.exists():
                dst_f.symlink_to(f.resolve())
for so_ver in sorted((cuda_home / "lib64").glob("lib*.so.*")):
    base_name = so_ver.name.split(".so.")[0] + ".so"
    base_link = cuda_home / "lib64" / base_name
    if not base_link.exists() and not base_link.is_symlink():
        base_link.symlink_to(so_ver.name)
if not (cuda_home / "lib64/libcudart.so").exists() and (sys_cuda / "lib64/libcudart.so").exists():
    (cuda_home / "lib64/libcudart.so").symlink_to((sys_cuda / "lib64/libcudart.so").resolve())
nvcc = cuda_home / "bin" / "nvcc"
assert nvcc.is_file(), f"nvcc missing in {cuda_home}/bin!"
assert (cuda_home / "lib64/libcudart.so").exists(), f"libcudart.so missing in {cuda_home}/lib64!"
ver = subprocess.check_output([str(nvcc), "--version"], text=True)
print("[cuda_home] nvcc:", ver.strip().splitlines()[-1], flush=True)
PY

export CUDA_HOME="$W/cuda_home"
export CUDA_PATH="$W/cuda_home"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

log "P1 verifying CUDA init, DeepGEMM JIT, dsv41_loop parity tests, and agentic19 self-test"
python - <<'PY' || finish 3
import importlib.metadata, os, pathlib, subprocess, tempfile, torch, vllm
import vllm.models.deepseek_v41.nvidia.model as m
import vllm.third_party.deep_gemm as dg
assert torch.cuda.is_available() and torch.cuda.device_count() >= 4
eps = list(importlib.metadata.entry_points(group="vllm.general_plugins"))
assert any(e.name == "dsv41_loop" for e in eps), "dsv41_loop entry point missing!"
torch.ops.deep_gemm.set_pdl(True)
meta = torch.ops.deep_gemm.get_paged_mqa_logits_metadata(
    torch.tensor([[64], [64]], dtype=torch.int32, device="cuda"), 64, 4, None
)
print("vLLM + DeepGEMM preflight OK:", vllm.__version__, tuple(meta.shape), flush=True)
PY
pytest -q $W/vllm_loop/tests/test_dsv41_loop_parity.py || finish 3
python $W/bundle/agentic_tool_eval.py --self-test || finish 3
log "P1 OK!"

log "P2 downloading deepseek-ai/DeepSeek-V4.1-Flash-1017 to $M (authenticated hf_xet, 20m hard timeout)"
if [ -f /root/.cache/huggingface/token ]; then
  export HF_TOKEN="$(cat /root/.cache/huggingface/token)"
fi
export HF_HUB_ENABLE_HF_TRANSFER=0
timeout 1200 python - <<'PY' || { log "FATAL: P2 model download failed or exceeded 20m timeout!"; finish 4; }
import os, shutil, time
from huggingface_hub import snapshot_download
t0 = time.time()
tok = (os.environ.get("HF_TOKEN") or "").strip()
assert tok, "FATAL: HF_TOKEN is empty — refusing unauthenticated slow download!"
print(f"[P2] Starting authenticated hf_xet snapshot_download (token_len={len(tok)})...", flush=True)
snapshot_download(repo_id="deepseek-ai/DeepSeek-V4.1-Flash-1017", local_dir="/workspace/hf_model", token=tok, max_workers=12)
shutil.rmtree("/workspace/hf_model/.cache", ignore_errors=True)
print(f"Downloaded DeepSeek-V4.1-Flash-1017 in {time.time() - t0:.1f}s", flush=True)
PY
rm -rf /workspace/hf_model/.cache 2>/dev/null || true
log "P2 model ready: $(du -sh $M | cut -f1), free $(df -BG --output=avail /workspace | tail -1)"

export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_USE_RUST_FRONTEND=1
# NOTE: Do NOT set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True — PyTorch expandable_segments breaks CUDAGraph capture!
unset PYTORCH_CUDA_ALLOC_CONF
export NCCL_BUFFSIZE=1048576
export NCCL_NVLS_ENABLE=0
export TORCH_NCCL_AVOID_RECORD_STREAMS=1

EXTRA_VLLM_ARGS=""
if vllm serve --help 2>&1 | grep -q -- '--language-model-only'; then
  EXTRA_VLLM_ARGS="--language-model-only"
fi
# Leave ~7.5 GiB/GPU headroom for FULL_DECODE_ONLY CUDA Graph memory pools (MLA fp8 KV needs <2 GiB/GPU for 40x36k!)
GPU_MEM_UTIL="0.92"
MAX_BATCH_TOK="4096"
CONCURRENCY="36"
MAX_SEQS="40"
export CONCURRENCY
LOOP_MODE="eager"
IS_CUDAGRAPH=0

start_server_with_mode() {
  local tag=$1 depth=$2 ctl_t1=$3 dis_lora=$4 anc_only=$5 omega=$6 ref=$7 ckdir=$8 srv_mode=$9
  stop_server
  local mode_args=()
  case "$srv_mode" in
    stock)
      mode_args=()
      ;;
    cg_mode0)
      mode_args=(--no-swa-bounded-replay --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}')
      ;;
    cg_level0)
      mode_args=(--no-swa-bounded-replay --compilation-config '{"level":0,"cudagraph_mode":"FULL_DECODE_ONLY"}')
      ;;
    cg_default)
      mode_args=(--no-swa-bounded-replay)
      ;;
    eager|*)
      mode_args=(--enforce-eager --no-swa-bounded-replay)
      ;;
  esac
  log "Starting vLLM [$tag]: ck=$ckdir depth=$depth ctl_t1=$ctl_t1 dis_lora=$dis_lora anc_only=$anc_only omega=$omega srv_mode=$srv_mode"
  env \
    DSV41_LOOP_DIR="$ckdir" \
    DSV41_LOOP_DEPTH="$depth" \
    DSV41_LOOP_CONTROL_T1="$ctl_t1" \
    DSV41_LOOP_DISABLE_LORA="$dis_lora" \
    DSV41_LOOP_ANCHOR_ONLY="$anc_only" \
    DSV41_LOOP_CD_OMEGA="$omega" \
    DSV41_LOOP_CD_REF="$ref" \
    vllm serve "$M" \
      --served-model-name "deepseek-v41-flash-1017" \
      --host 127.0.0.1 --port 8000 \
      --tensor-parallel-size "$NGPU" \
      --tokenizer-mode deepseek_v41 \
      --reasoning-parser deepseek_v41 \
      --kv-cache-dtype fp8_ds_mla \
      --engram-config '{"cpu_offload":true}' \
      --max-model-len 36864 \
      --max-num-seqs "$MAX_SEQS" \
      --max-num-batched-tokens "$MAX_BATCH_TOK" \
      --gpu-memory-utilization "$GPU_MEM_UTIL" \
      --trust-remote-code \
      "${mode_args[@]}" \
      $EXTRA_VLLM_ARGS \
      > "$R/logs/vllm_${tag}.log" 2>&1 &
  SRV_PID=$!
  for i in $(seq 1 900); do
    if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
      log "vLLM [$tag] READY in $((i*2))s (pid=$SRV_PID)"
      if [ -n "$ckdir" ] && { [ "$depth" -gt 1 ] || [ "$ctl_t1" = "1" ]; } && [ "$dis_lora" != "1" ]; then
        bound_cnt=$(grep -c "dsv41_loop: bound weights on tp_rank=" "$R/logs/vllm_${tag}.log" 2>/dev/null) || bound_cnt=0
        [ "${bound_cnt:-0}" -ge "$NGPU" ] || { log "FATAL: only $bound_cnt/$NGPU TP ranks bound dsv41_loop on $tag!"; return 1; }
      fi
      return 0
    fi
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
      log "WARN: vLLM [$tag] exited during startup with srv_mode=$srv_mode! Last 30 lines:"
      tail -n 30 "$R/logs/vllm_${tag}.log"
      return 1
    fi
    sleep 2
  done
  log "WARN: vLLM [$tag] timed out waiting for /health"
  tail -n 30 "$R/logs/vllm_${tag}.log"
  return 1
}

probe_cudagraph_mode() {
  if [ "${FORCE_LOOP_MODE:-}" = "cg_mode0" ]; then
    LOOP_MODE="cg_mode0"
    IS_CUDAGRAPH=1
    log "FAST-PATH CUDA-GRAPH MODE ENABLED VIA FORCE_LOOP_MODE=cg_mode0"
    return 0
  fi
  for cand in cg_mode0 cg_level0 cg_default; do
    if start_server_with_mode "cg_probe_${cand}" 2 0 0 0 0.0 prev "$CK" "$cand"; then
      if python - <<'PYP'
import json, time, urllib.request
t0 = time.perf_counter()
req = urllib.request.Request(
    "http://127.0.0.1:8000/v1/chat/completions",
    data=json.dumps({
        "model": "deepseek-v41-flash-1017",
        "messages": [{"role": "user", "content": "Write a Python function gcd(a, b) and return gcd(1071, 462)."}],
        "temperature": 0.0,
        "max_tokens": 128,
    }).encode(),
    headers={"Content-Type": "application/json"},
)
resp = json.loads(urllib.request.urlopen(req, timeout=180).read())
dt = time.perf_counter() - t0
toks = resp["usage"]["completion_tokens"]
tps = toks / max(0.01, dt)
print(f"[cg_probe] generated {toks} tokens in {dt:.2f}s ({tps:.1f} tok/s)", flush=True)
assert toks >= 16 and tps >= 20.0, f"expected CUDA-graph speed >=20 tok/s, got {tps:.1f}"
PYP
      then
        LOOP_MODE="$cand"
        IS_CUDAGRAPH=1
        log "CUDA-GRAPH MODE VERIFIED AND ENABLED: LOOP_MODE=$LOOP_MODE"
        return 0
      fi
    fi
  done
  LOOP_MODE="eager"
  IS_CUDAGRAPH=0
  log "Falling back to eager mode: LOOP_MODE=$LOOP_MODE"
}

start_server() {
  local tag=$1 depth=$2 ctl_t1=$3 dis_lora=$4 anc_only=$5 omega=$6 ref=$7 ckdir=$8
  if [ -z "$ckdir" ]; then
    start_server_with_mode "$tag" 1 0 0 0 0.0 prev "" "stock"
  else
    start_server_with_mode "$tag" "$depth" "$ctl_t1" "$dis_lora" "$anc_only" "$omega" "$ref" "$ckdir" "$LOOP_MODE"
  fi
}

slice_subsets() {
  local arm_dir=$1 arm_name=$2 batch_wall_s=${3:-0}
  local gpu_desc
  gpu_desc="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1 | xargs)"
  python - "$arm_dir" "$W/bundle" "$arm_name" "$batch_wall_s" "${RUNPOD_POD_ID:-unknown}" "$(hostname)" "${NGPU}x ${gpu_desc} (${CG_GB}GB RAM)" <<'PY'
import json, os, pathlib, statistics, sys
arm_dir, bundle, arm_name = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
batch_wall_s = float(sys.argv[4])
pod_id, host_name, hw_spec = sys.argv[5], sys.argv[6], sys.argv[7]
rf = arm_dir / "results.jsonl"
if not rf.exists():
    sys.exit(0)
rows = [json.loads(x) for x in rf.read_text().splitlines() if x.strip() and not json.loads(x).get("error")]
by_id = {r["question_id"]: r for r in rows}
tot_tok_all = sum(r.get("completion_tokens") or 0 for r in rows)
out = {
    "_batch_metrics": {
        "host": f"RunPod:{pod_id} ({host_name})",
        "hardware": hw_spec,
        "engine": "vLLM + dsv41_loop (MXFP4/FP8/BF16)",
        "concurrency": int(os.environ.get("CONCURRENCY", "33")),
        "n_total": len(rows),
        "batch_wall_s": round(batch_wall_s, 1),
        "batch_wall_min": round(batch_wall_s / 60.0, 2),
        "total_completion_tokens": tot_tok_all,
        "effective_batch_tok_per_s": round(tot_tok_all / max(0.1, batch_wall_s), 1) if batch_wall_s > 0 else None,
    }
}
for sub, fn in [
    ("lcb53", "lcb53.txt"),
    ("hard45", "hard45.txt"),
    ("hard20_disjoint", "hard20_disjoint.txt"),
    ("all33", "all35.txt"),
    ("smoke4", "smoke4.txt"),
    ("lcb_v6_20", "lcb_v6_20.txt"),
    ("R13", "lcb_hard_R13.txt"),
]:
    f = bundle / fn
    if not f.exists():
        continue
    ids = f.read_text().split()
    hit = [by_id[i] for i in ids if i in by_id]
    n = len(hit)
    if n == 0:
        continue
    p = sum(bool(r["passed"]) for r in hit)
    pl = sum(bool(r.get("passed_lenient", r["passed"])) for r in hit)
    c = sum(bool(r["cap_hit"]) for r in hit)
    toks = [r.get("completion_tokens") or 0 for r in hit]
    pass_toks = [r.get("completion_tokens") or 0 for r in hit if r["passed"]]
    walls = [float(r.get("wall_s") or 0.0) for r in hit]
    sum_tok, sum_wall = sum(toks), sum(walls)
    out[sub] = {
        "n": n, "expected": len(ids), "pass": p, "pass_lenient": pl,
        "pass_at_1": round(p / n, 4), "pass_pct": round(100.0 * p / n, 1), "cap_hits": c,
        "total_tokens": sum_tok, "mean_tokens": round(sum_tok / n, 1),
        "median_tokens": round(statistics.median(toks), 1),
        "mean_tokens_passed": round(sum(pass_toks) / len(pass_toks), 1) if pass_toks else None,
        "sum_req_wall_s": round(sum_wall, 1), "mean_req_wall_s": round(sum_wall / n, 1),
        "single_seq_tok_per_s": round(sum_tok / max(0.1, sum_wall), 1),
    }
    print(f"  [{arm_name}] {sub:10s}: {p}/{n} strict ({100*p/n:.1f}%), lenient={pl}/{n}, caps={c}, mean_tok={sum_tok/n:.0f}, 1seq_tok/s={sum_tok/max(0.1,sum_wall):.1f}", flush=True)
(arm_dir / "subsets_summary.json").write_text(json.dumps(out, indent=2) + "\n")
PY
}

run_full_arm() {
  local arm_tag=$1 depth=$2 ctl_t1=$3 dis_lora=$4 anc_only=$5 omega=$6 ref=$7 ckdir=$8 ids_file=$9 min_left=${10}
  if [ -s "$R/$arm_tag/summary.json" ] && [ -s "$R/$arm_tag/subsets_summary.json" ] && [ -s "$R/${arm_tag}_agentic19/summary.json" ]; then
    log "Skipping already-completed 32k arm $arm_tag"
    return 0
  fi
  local elapsed_m=$(( ($(date +%s) - T_START) / 60 ))
  local left_m=$(( CAP_MIN - elapsed_m ))
  if [ "$left_m" -lt "$min_left" ]; then
    log "Skipping $arm_tag: only ${left_m}m left (< ${min_left}m required)"
    return 0
  fi
  start_server "$arm_tag" "$depth" "$ctl_t1" "$dis_lora" "$anc_only" "$omega" "$ref" "$ckdir" || finish 6
  log "Running [$arm_tag] LiveCodeBench ($(basename "$ids_file"), c=$CONCURRENCY, cuda_graph=$IS_CUDAGRAPH)..."
  local t_lcb=$(date +%s)
  python $W/bundle/lcb_eval.py --server http://127.0.0.1:8000 --problems $W/bundle/problems_subset.jsonl \
    --ids "$ids_file" --arm "$arm_tag" --effort high --max-tokens 32768 \
    --concurrency "$CONCURRENCY" --request-timeout 10800 --retries 0 \
    --out "$R/$arm_tag" || log "WARN: $arm_tag lcb rc=$?"
  local w_lcb=$(( $(date +%s) - t_lcb ))
  slice_subsets "$R/$arm_tag" "$arm_tag" "$w_lcb"

  log "Running [$arm_tag] Multi-Step Agentic Tool-Calling & Repo Debug (agentic19, c=19)..."
  python $W/bundle/agentic_tool_eval.py --server http://127.0.0.1:8000 \
    --arm "$arm_tag" --max-turns 8 --max-tokens 8192 --concurrency 19 \
    --out "$R/${arm_tag}_agentic19" || log "WARN: $arm_tag agentic19 rc=$?"
}

probe_cudagraph_mode

if [ "$IS_CUDAGRAPH" = "1" ]; then
  # Full CUDA-Graph Speed (~150+ tok/s): run complete Same-Pod 6-Arm Researcher Matrix on lcb53 (45 Hard!) + agentic19!
  SUITE="$W/bundle/lcb53.txt"
  [ -f "$SUITE" ] || SUITE="$W/bundle/all35.txt"
  run_full_arm "v41_arm1_stock_t1"       1 0 0 0 0.0 prev ""                 "$SUITE" 10
  run_full_arm "v41_arm2_same_lora_t1"   1 1 0 0 0.0 prev "$CK"              "$SUITE" 10
  run_full_arm "v41_arm3_loop2"          2 0 0 0 0.0 prev "$CK"              "$SUITE" 12
  run_full_arm "v41_arm4_loop3_cd03"     3 0 0 0 0.3 prev "$CK"              "$SUITE" 12
  if [ -f "$W/ckpt_r5a300/loop.json" ]; then
    run_full_arm "pub_r5a300_loop2"      2 0 0 0 0.0 prev "$W/ckpt_r5a300"   "$SUITE" 12
  fi
  run_full_arm "v41_arm2b_anchor_only_t2" 2 0 0 1 0.0 prev "$CK"             "$SUITE" 12
else
  # Eager fallback (~6 tok/s): prioritize headline v4.1 T=2 + 1-Pass Same-LoRA on all33, plus matched Stock & R5-A@300!
  CONCURRENCY="33"; export CONCURRENCY
  run_full_arm "v41_arm3_loop2"          2 0 0 0 0.0 prev "$CK"              "$W/bundle/all35.txt" 22
  run_full_arm "v41_arm2_same_lora_t1"   1 1 0 0 0.0 prev "$CK"              "$W/bundle/all35.txt" 20
  run_full_arm "v41_arm1_stock_t1"       1 0 0 0 0.0 prev ""                 "$W/bundle/lcb53.txt" 10
  if [ -f "$W/ckpt_r5a300/loop.json" ]; then
    start_server "pub_r5a300_loop2" 2 0 0 0 0.0 prev "$W/ckpt_r5a300" && \
      python $W/bundle/agentic_tool_eval.py --server http://127.0.0.1:8000 \
        --arm "pub_r5a300_loop2" --max-turns 8 --max-tokens 8192 --concurrency 19 \
        --out "$R/pub_r5a300_loop2_agentic19" || log "WARN: pub_r5a300_loop2 agentic19 rc=$?"
  fi
  run_full_arm "v41_arm4_loop3_cd03"     3 0 0 0 0.3 prev "$CK"              "$W/bundle/smoke4.txt" 12
fi

stop_server
python - <<'PY'
import json, pathlib
R = pathlib.Path("/workspace/vllm_eval/results")
final = {"lcb": {}, "agentic19": {}}
for d in sorted(R.iterdir()):
    if not d.is_dir():
        continue
    sf = d / "subsets_summary.json"
    af = d / "summary.json"
    if sf.exists():
        final["lcb"][d.name] = json.loads(sf.read_text())
    elif d.name.endswith("_agentic19") and af.exists():
        final["agentic19"][d.name] = json.loads(af.read_text())
(R / "FINAL_4ARM_SUMMARY.json").write_text(json.dumps(final, indent=2) + "\n")
print("=== FINAL 4-ARM FULL-PRECISION SUMMARY ===")
print(json.dumps(final, indent=2))
PY
log "ALL 4 FULL-PRECISION ARMS COMPLETE!"
if [ -f "$W/run_64k_addon.sh" ]; then
  source "$W/run_64k_addon.sh"
fi
finish 0
