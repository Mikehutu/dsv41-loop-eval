#!/usr/bin/env bash
# Full-Resolution vLLM Looped Evaluation Runner for DeepSeek-V4.1-Flash-1017
# Supports:
#   - Single-node 4x/8x >=94GB GPUs (H200, B200, RTX PRO 6000 96GB SM120, H100 NVL)
#   - Multi-node Merged NVIDIA DGX Sparks (4x or 8x 128GB GB10 SM121 over Ray + 200GbE QSFP)
#     * Auto-propagates DSV41_LOOP_* & CUDA_HOME env vars across Ray workers
#     * Auto-switches to NVMe disk_offload on <200 GiB unified-memory nodes at TP<8 (avoids 47.2 GiB/rank Engram OOM)
#     * Hard-verifies all TP ranks bound dsv41_loop weights before starting generation
set -euo pipefail

W=${W:-/workspace/vllm_eval}
M=${M:-/workspace/hf_model}
R=${R:-$W/results}
CK=${CK:-$W/ckpt_r4bp200}
PROBLEMS=${PROBLEMS:-$W/bundle/problems_subset.jsonl}
CAP_MIN=${CAP_MIN:-120}
T_START=$(date +%s)
SRV_PID=

log() { echo "$(date '+%F %T') [vllm-eval] $*"; }
stop_server() {
  if [ -n "${SRV_PID:-}" ] && kill -0 "$SRV_PID" 2>/dev/null; then
    kill -TERM "$SRV_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 1; done
    kill -KILL "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
  fi
  SRV_PID=
}
trap stop_server EXIT INT TERM HUP

mkdir -p "$R/logs"

EXTRA_DIST=()
if command -v ray >/dev/null 2>&1 && ray status >/dev/null 2>&1; then
  NGPU=$(ray status 2>/dev/null | awk '/GPU/ {split($1,a,"/"); print int(a[2]); exit}')
  [ -z "${NGPU:-}" ] || [ "$NGPU" -lt 1 ] && NGPU=4
  EXTRA_DIST=(--distributed-executor-backend ray)
else
  NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')
fi
VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
RAM_GB=$(awk '/MemTotal:/ {print int($2/1048576)}' /proc/meminfo 2>/dev/null || free -g | awk '/Mem:/ {print $2}')
CG_BYTES=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo max)
if [ "$CG_BYTES" != "max" ] && [ -n "$CG_BYTES" ]; then CG_GB=$(( CG_BYTES / 1073741824 )); else CG_GB=$RAM_GB; fi

[ "$NGPU" -ge 4 ] || { log "FATAL: need >= 4 total GPUs (local or Ray cluster), got $NGPU"; exit 2; }
[ "$VRAM_MIB" -ge 90000 ] || { log "FATAL: need >= 90 GiB VRAM/unified memory per GPU, got ${VRAM_MIB} MiB"; exit 2; }

# Unified-memory DGX Spark check (<200 GiB node RAM at TP<8):
# DeepSeek-V4.1 has two Engram layers (1 & 14) totaling 47.2 GiB/rank if cpu_offload=true.
if [ "${CG_GB:-512}" -lt 200 ] && [ "$NGPU" -lt 8 ]; then
  ENGRAM_CFG='{"disk_offload":true}'
  GPU_UTIL="0.80"
  MAX_SEQS="12"
  MAX_BTOK="2048"
  CONCURRENCY="12"
  log "Unified-memory / <200 GiB node detected (${CG_GB} GiB, TP=$NGPU): using Engram disk_offload=true, util=$GPU_UTIL, concurrency=$CONCURRENCY"
else
  ENGRAM_CFG='{"cpu_offload":true}'
  GPU_UTIL="0.95"
  MAX_SEQS="35"
  MAX_BTOK="4096"
  CONCURRENCY="${CONCURRENCY:-33}"
fi

export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_USE_RUST_FRONTEND=1
unset PYTORCH_CUDA_ALLOC_CONF
export NCCL_BUFFSIZE=1048576
export NCCL_NVLS_ENABLE=0
export TORCH_NCCL_AVOID_RECORD_STREAMS=1

# DeepGEMM's C++ JIT & FlashInfer SM120/SM121 require nvcc >= 12.9 + unversioned libcudart.so in CUDA_HOME.
# Supports both x86_64 and aarch64 SBSA (DGX Spark GB10).
if ! { [ -x /usr/local/cuda/bin/nvcc ] && /usr/local/cuda/bin/nvcc --version | grep -qE 'release (12\.9|1[3-9]\.)' \
  && { [ -e /usr/local/cuda/lib64/libcudart.so ] || [ -e /usr/local/cuda/targets/sbsa-linux/lib/libcudart.so ]; }; }; then
  python - "$W/cuda_home" <<'PY'
import pathlib, shutil, site, subprocess, sys
cuda_home = pathlib.Path(sys.argv[1])
if cuda_home.exists():
    shutil.rmtree(cuda_home)
for sub in ("bin", "include", "lib64"):
    (cuda_home / sub).mkdir(parents=True, exist_ok=True)
(cuda_home / "lib").symlink_to("lib64")
roots, nvcc_roots = [], []
for sp_str in site.getsitepackages():
    nv = pathlib.Path(sp_str) / "nvidia"
    if not nv.is_dir(): continue
    for nb in sorted(nv.rglob("bin/nvcc"), reverse=True):
        nvcc_roots.append(nb.parent.parent)
    for d in sorted(nv.iterdir()):
        if d.is_dir():
            roots.append(d)
            for sub in sorted(d.iterdir()):
                if sub.is_dir() and sub.name not in ("bin", "include", "lib", "lib64", "nvvm", "share"):
                    roots.append(sub)
ordered = nvcc_roots + [r for r in roots if r not in nvcc_roots]
def merge(src, dst, copy_files=False):
    if not src.is_dir(): return
    for it in src.rglob("*"):
        t = dst / it.relative_to(src)
        if it.is_dir(): t.mkdir(parents=True, exist_ok=True)
        elif not t.exists() and not t.is_symlink():
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(it, t) if (copy_files and not it.is_symlink()) else t.symlink_to(it.resolve())
for r in ordered:
    merge(r / "bin", cuda_home / "bin", copy_files=True)
    if (r / "nvvm").is_dir() and not (cuda_home / "nvvm").exists():
        (cuda_home / "nvvm").symlink_to((r / "nvvm").resolve())
    merge(r / "include", cuda_home / "include")
    merge(r / "lib", cuda_home / "lib64")
    merge(r / "lib64", cuda_home / "lib64")
sys_cuda = pathlib.Path("/usr/local/cuda")
if not (cuda_home / "bin/nvcc").exists() and (sys_cuda / "bin/nvcc").exists():
    merge(sys_cuda / "bin", cuda_home / "bin", copy_files=True)
    if (sys_cuda / "nvvm").is_dir() and not (cuda_home / "nvvm").exists():
        (cuda_home / "nvvm").symlink_to((sys_cuda / "nvvm").resolve())
    merge(sys_cuda / "include", cuda_home / "include")
    merge(sys_cuda / "targets/sbsa-linux/include", cuda_home / "include")
    merge(sys_cuda / "lib64", cuda_home / "lib64")
    merge(sys_cuda / "targets/sbsa-linux/lib", cuda_home / "lib64")
for hdr in ("cuda.h", "cudaProfiler.h"):
    for inc in (sys_cuda / "include", sys_cuda / "targets/sbsa-linux/include"):
        if (inc / hdr).is_file() and not (cuda_home / "include" / hdr).exists():
            (cuda_home / "include" / hdr).symlink_to((inc / hdr).resolve())
for st_dir in (sys_cuda / "lib64/stubs", sys_cuda / "targets/sbsa-linux/lib/stubs"):
    if st_dir.is_dir() and not (cuda_home / "lib64/stubs").exists():
        (cuda_home / "lib64/stubs").symlink_to(st_dir.resolve())
for sp_str in site.getsitepackages():
    tlib = pathlib.Path(sp_str) / "torch" / "lib"
    if tlib.is_dir():
        for f in tlib.glob("libcudart.so*"):
            if not (cuda_home / "lib64" / f.name).exists():
                (cuda_home / "lib64" / f.name).symlink_to(f.resolve())
for so_ver in sorted((cuda_home / "lib64").glob("lib*.so.*")):
    base_link = cuda_home / "lib64" / (so_ver.name.split(".so.")[0] + ".so")
    if not base_link.exists() and not base_link.is_symlink():
        base_link.symlink_to(so_ver.name)
assert (cuda_home / "bin/nvcc").is_file(), "Install nvidia-cuda-nvcc>=12.9 or nvidia-cuda-nvcc-cu12>=12.9!"
print("[cuda_home]", subprocess.check_output([str(cuda_home / "bin/nvcc"), "--version"], text=True).strip().splitlines()[-1])
PY
  export CUDA_HOME="$W/cuda_home"
  export CUDA_PATH="$W/cuda_home"
  export PATH="$CUDA_HOME/bin:$PATH"
  export LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/targets/sbsa-linux/lib:${LIBRARY_PATH:-}"
  export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/targets/sbsa-linux/lib:${LD_LIBRARY_PATH:-}"
fi

EXTRA_VLLM_ARGS=()
if vllm serve --help 2>&1 | grep -q -- '--language-model-only'; then
  EXTRA_VLLM_ARGS+=(--language-model-only)
fi

start_server() {
  local tag=$1 depth=$2 zero=$3 omega=$4 ref=$5 ckdir=$6
  stop_server
  log "Starting vLLM server [$tag]: ckpt=$ckdir depth=$depth zero=$zero omega=$omega ref=$ref tp=$NGPU (${EXTRA_DIST[*]:-local}) engram=$ENGRAM_CFG"
  env \
    VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY="DSV41_LOOP_,CUDA_,NCCL_,GLOO_,TP_,TORCH_,FLASHINFER_" \
    VLLM_RAY_EXTRA_ENV_VARS_TO_COPY="DSV41_LOOP_DIR,DSV41_LOOP_DEPTH,DSV41_LOOP_ZERO,DSV41_LOOP_CD_OMEGA,DSV41_LOOP_CD_REF,DSV41_LOOP_ANCHOR_ONLY,CUDA_HOME,CUDA_PATH,LIBRARY_PATH,LD_LIBRARY_PATH,PATH" \
    DSV41_LOOP_DIR="$ckdir" \
    DSV41_LOOP_DEPTH="$depth" \
    DSV41_LOOP_ZERO="$zero" \
    DSV41_LOOP_CD_OMEGA="$omega" \
    DSV41_LOOP_CD_REF="$ref" \
    vllm serve "$M" \
      --served-model-name "deepseek-v41-flash-1017" \
      --host 127.0.0.1 --port 8000 \
      --tensor-parallel-size "$NGPU" \
      "${EXTRA_DIST[@]}" \
      "${EXTRA_VLLM_ARGS[@]}" \
      --tokenizer-mode deepseek_v41 \
      --reasoning-parser deepseek_v41 \
      --kv-cache-dtype fp8_ds_mla \
      --engram-config "$ENGRAM_CFG" \
      --max-model-len 36864 \
      --max-num-seqs "$MAX_SEQS" \
      --max-num-batched-tokens "$MAX_BTOK" \
      --gpu-memory-utilization "$GPU_UTIL" \
      --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
      --no-swa-bounded-replay \
      --trust-remote-code \
      > "$R/logs/vllm_${tag}.log" 2>&1 &
  SRV_PID=$!
  for i in $(seq 1 1800); do
    kill -0 "$SRV_PID" 2>/dev/null || { tail -n 50 "$R/logs/vllm_${tag}.log"; return 1; }
    if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
      log "vLLM server [$tag] READY in $((i*2))s"
      if [ "$depth" -gt 1 ]; then
        local bound_cnt
        bound_cnt=$(grep -c "dsv41_loop: bound weights on tp_rank=" "$R/logs/vllm_${tag}.log" 2>/dev/null) || bound_cnt=0
        if ! [ "${bound_cnt:-0}" -ge "$NGPU" ]; then
          log "FATAL: Expected $NGPU TP ranks to bind dsv41_loop weights, saw $bound_cnt!"
          grep "dsv41_loop" "$R/logs/vllm_${tag}.log" || true
          return 1
        fi
        log "Verified all $bound_cnt/$NGPU TP ranks bound dsv41_loop!"
      fi
      return 0
    fi
    sleep 2
  done
  return 1
}

run_live_math_probe() {
  python - "$1" <<'PY'
import json, sys, urllib.request
payload = {
    "model": "deepseek-v41-flash-1017",
    "messages": [{"role": "user", "content": "What is 17 * 23 + 19? Put the final integer in \\boxed{}."}],
    "max_tokens": 256,
    "temperature": 0.0,
    "seed": 42,
}
req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=300) as r:
    d = json.loads(r.read())
msg = d["choices"][0]["message"]
full = (msg.get("reasoning_content") or "") + "\n" + (msg.get("content") or "")
assert "410" in full, f"Math sanity probe failed: {full!r}"
open(sys.argv[1], "w").write(json.dumps({"ok": True, "tokens": (d.get("usage") or {}).get("completion_tokens"), "content": msg.get("content")}, indent=2) + "\n")
print("[math-probe] OK (410 verified)")
PY
}

slice_subsets() {
  local arm_dir=$1 arm_name=$2 batch_wall_s=${3:-0}
  local gpu_desc
  gpu_desc="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1 | xargs)"
  python - "$arm_dir" "$W/bundle" "$arm_name" "$batch_wall_s" "${RUNPOD_POD_ID:-local}" "$(hostname)" "${NGPU}x ${gpu_desc} (${CG_GB}GB RAM)" "$CONCURRENCY" <<'PY'
import json, pathlib, statistics, sys
arm_dir, bundle, arm_name = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
batch_wall_s, pod_id, host_name, hw_spec, conc = float(sys.argv[4]), sys.argv[5], sys.argv[6], sys.argv[7], int(sys.argv[8])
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
        "concurrency": conc,
        "n_total": len(rows),
        "batch_wall_s": round(batch_wall_s, 1),
        "batch_wall_min": round(batch_wall_s / 60.0, 2),
        "total_completion_tokens": tot_tok_all,
        "effective_batch_tok_per_s": round(tot_tok_all / max(0.1, batch_wall_s), 1) if batch_wall_s > 0 else None,
    }
}
for sub, fn in [("all33", "lcb_all33.txt"), ("smoke4", "lcb_smoke4.txt"), ("lcb_v6_20", "lcb_v6_20.txt"), ("R13", "lcb_hard_R13.txt")]:
    f = bundle / fn
    if not f.exists():
        f = bundle / fn.replace("lcb_", "").replace("all33", "all35")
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
        "n": n, "expected": len(ids), "pass": p, "pass_lenient": pl, "pass_at_1": round(p / n, 4),
        "cap_hits": c, "total_tokens": sum_tok, "mean_tokens": round(sum_tok / n, 1),
        "median_tokens": round(statistics.median(toks), 1),
        "mean_tokens_passed": round(sum(pass_toks) / len(pass_toks), 1) if pass_toks else None,
        "sum_req_wall_s": round(sum_wall, 1), "mean_req_wall_s": round(sum_wall / n, 1),
        "median_req_wall_s": round(statistics.median(walls), 1), "max_req_wall_s": round(max(walls), 1),
        "single_seq_tok_per_s": round(sum_tok / max(0.1, sum_wall), 1),
    }
(arm_dir / "subsets_summary.json").write_text(json.dumps(out, indent=2) + "\n")
PY
}

CK_LABEL=$(basename "$CK")
ALL_IDS="$W/bundle/lcb_all33.txt"
[ -f "$ALL_IDS" ] || ALL_IDS="$W/bundle/all35.txt"

run_arm() {
  local arm_tag=$1 depth=$2 omega=$3 ref=$4 ckdir=$5 min_left=$6
  local left_m=$(( CAP_MIN - ($(date +%s) - T_START) / 60 ))
  [ "$left_m" -ge "$min_left" ] || { log "Skipping $arm_tag (${left_m}m < ${min_left}m)"; return 0; }
  start_server "$arm_tag" "$depth" 0 "$omega" "$ref" "$ckdir"
  run_live_math_probe "$R/${arm_tag}_probe.json"
  local t0=$(date +%s)
  python "$W/bundle/lcb_eval.py" --server http://127.0.0.1:8000 --problems "$PROBLEMS" \
    --ids "$ALL_IDS" --arm "$arm_tag" --effort high --max-tokens 32768 --concurrency "$CONCURRENCY" --retries 2 \
    --out "$R/$arm_tag"
  slice_subsets "$R/$arm_tag" "$arm_tag" "$(( $(date +%s) - t0 ))"
}

run_arm "${CK_LABEL}_loop2"    2 0.0 prev "$CK" 20
run_arm "${CK_LABEL}_loop2_cd" 2 0.3 prev "$CK" 22
run_arm "${CK_LABEL}_loop3"    3 0.0 prev "$CK" 24
run_arm "${CK_LABEL}_loop3_cd" 3 0.3 prev "$CK" 24
if [ -f "$W/ckpt_r5a/loop.json" ]; then
  run_arm "r5a_loop2"    2 0.0 prev "$W/ckpt_r5a" 22
  run_arm "r5a_loop2_cd" 2 0.3 prev "$W/ckpt_r5a" 22
  run_arm "r5a_loop3"    3 0.0 prev "$W/ckpt_r5a" 24
  run_arm "r5a_loop3_cd" 3 0.3 prev "$W/ckpt_r5a" 24
fi
stop_server
