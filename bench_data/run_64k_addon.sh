#!/bin/bash
# 64k-Token Uncapped LiveCodeBench v6 Add-On (lcb53 = all33 + 20 disjoint Hard = 45 Hard problems)
# Sourced automatically at the end of run_vllm_v4_4arm.sh on the same 4x RTX PRO 6000 pod (zero extra download!).

log "=== STARTING 64K UNCAPPED LIVECODEBENCH ADD-ON (lcb53, --max-tokens 65536, --max-model-len 69632) ==="

if [ "${IS_CUDAGRAPH:-0}" != "1" ]; then
  log "Skipping 64k uncapped add-on because IS_CUDAGRAPH=${IS_CUDAGRAPH:-0} (eager mode too slow)"
  return 0 2>/dev/null || exit 0
fi

MAX_SEQS_64K="32"
CONCURRENCY_64K="28"
GPU_MEM_UTIL_64K="0.93"

start_server_64k() {
  local tag=$1 depth=$2 ctl_t1=$3 dis_lora=$4 anc_only=$5 omega=$6 ref=$7 ckdir=$8
  local srv_mode="$LOOP_MODE"
  [ -z "$ckdir" ] && srv_mode="stock"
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
  log "Starting 64k vLLM [$tag]: ck=$ckdir depth=$depth ctl_t1=$ctl_t1 omega=$omega srv_mode=$srv_mode max_len=69632"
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
      --max-model-len 69632 \
      --max-num-seqs "$MAX_SEQS_64K" \
      --max-num-batched-tokens "$MAX_BATCH_TOK" \
      --gpu-memory-utilization "$GPU_MEM_UTIL_64K" \
      --trust-remote-code \
      "${mode_args[@]}" \
      $EXTRA_VLLM_ARGS \
      > "$R/logs/vllm_${tag}.log" 2>&1 &
  SRV_PID=$!
  for i in $(seq 1 900); do
    if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
      log "64k vLLM [$tag] READY in $((i*2))s (pid=$SRV_PID)"
      if [ -n "$ckdir" ] && { [ "$depth" -gt 1 ] || [ "$ctl_t1" = "1" ]; } && [ "$dis_lora" != "1" ]; then
        local bound_cnt
        bound_cnt=$(grep -c "dsv41_loop: bound weights on tp_rank=" "$R/logs/vllm_${tag}.log" 2>/dev/null) || bound_cnt=0
        [ "${bound_cnt:-0}" -ge "$NGPU" ] || { log "FATAL: only $bound_cnt/$NGPU TP ranks bound dsv41_loop on $tag!"; return 1; }
      fi
      return 0
    fi
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
      log "WARN: 64k vLLM [$tag] exited during startup! Last 30 lines:"
      tail -n 30 "$R/logs/vllm_${tag}.log"
      return 1
    fi
    sleep 2
  done
  log "WARN: 64k vLLM [$tag] timed out waiting for /health"
  tail -n 30 "$R/logs/vllm_${tag}.log"
  return 1
}

write_64k_summary() {
  python - <<'PY64'
import json, pathlib
R = pathlib.Path("/workspace/vllm_eval/results")
final = {"lcb_32k": {}, "lcb_64k": {}, "agentic19": {}}
for d in sorted(R.iterdir()):
    if not d.is_dir():
        continue
    sf = d / "subsets_summary.json"
    af = d / "summary.json"
    if sf.exists():
        bucket = "lcb_64k" if "_64k_" in d.name else "lcb_32k"
        final[bucket][d.name] = json.loads(sf.read_text())
    elif d.name.endswith("_agentic19") and af.exists():
        final["agentic19"][d.name] = json.loads(af.read_text())
(R / "FINAL_64K_SUMMARY.json").write_text(json.dumps(final, indent=2) + "\n")
PY64
}

run_64k_arm() {
  local arm_tag=$1 src_32k=$2 depth=$3 ctl_t1=$4 dis_lora=$5 anc_only=$6 omega=$7 ref=$8 ckdir=$9 ids_file=${10} min_left=${11}
  if [ -s "$R/$arm_tag/summary.json" ] && [ -s "$R/$arm_tag/subsets_summary.json" ]; then
    log "Skipping already-completed 64k arm $arm_tag"
    return 0
  fi
  local elapsed_m=$(( ($(date +%s) - T_START) / 60 ))
  local left_m=$(( CAP_MIN - elapsed_m ))
  if [ "$left_m" -lt "$min_left" ]; then
    log "Skipping 64k arm $arm_tag: only ${left_m}m left (< ${min_left}m required)"
    return 0
  fi
  # Seed non-capped (cap_hit == False) trajectories from the paired same-pod 32k arm so 65,536-token evaluation
  # isolates the exact causal effect of lifting the 32k cap on cap_hit==True problems (~3x faster, zero sampling noise!)
  mkdir -p "$R/$arm_tag"
  if [ -f "$R/$src_32k/results.jsonl" ] && [ ! -f "$R/$arm_tag/results.jsonl" ]; then
    python - "$R/$src_32k/results.jsonl" "$R/$arm_tag/results.jsonl" "$arm_tag" <<'PYSEED'
import json, pathlib, sys
src, dst, tag = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
kept, caps = [], 0
for line in src.read_text().splitlines():
    if not line.strip():
        continue
    r = json.loads(line)
    if r.get("cap_hit", False):
        caps += 1
    else:
        r["arm"] = tag
        r["seeded_from_32k"] = True
        kept.append(json.dumps(r))
dst.write_text("\n".join(kept) + ("\n" if kept else ""))
print(f"[64k-seed] {tag}: reused {len(kept)} non-capped (<32k EOS) items, re-running {caps} cap-hit items at 65,536 max tokens!", flush=True)
PYSEED
  fi
  start_server_64k "$arm_tag" "$depth" "$ctl_t1" "$dis_lora" "$anc_only" "$omega" "$ref" "$ckdir" || return 1
  log "Running 64k Uncapped [$arm_tag] LiveCodeBench ($(basename "$ids_file"), max_tokens=65536, c=$CONCURRENCY_64K)..."
  local t_lcb=$(date +%s)
  python $W/bundle/lcb_eval.py --server http://127.0.0.1:8000 --problems $W/bundle/problems_subset.jsonl \
    --ids "$ids_file" --arm "$arm_tag" --effort high --max-tokens 65536 \
    --concurrency "$CONCURRENCY_64K" --request-timeout 10800 --retries 0 \
    --out "$R/$arm_tag" || log "WARN: $arm_tag 64k lcb rc=$?"
  local w_lcb=$(( $(date +%s) - t_lcb ))
  slice_subsets "$R/$arm_tag" "$arm_tag" "$w_lcb"
  write_64k_summary
}

SUITE_64K="$W/bundle/lcb53.txt"
[ -f "$SUITE_64K" ] || SUITE_64K="$W/bundle/all35.txt"

# Determine which v4.1 looped arm (loop2 vs loop3_cd03) scored higher at 32k so we run the strongest one FIRST!
FIRST_LOOP="loop3_cd03"
FIRST_LOOP=$(python - <<'PYBEST' 2>/dev/null || echo "loop3_cd03"
import json, pathlib
R = pathlib.Path("/workspace/vllm_eval/results")
def score(arm):
    p = R / arm / "subsets_summary.json"
    if not p.is_file():
        return -1
    s = json.loads(p.read_text())
    return s.get("lcb53", s.get("all33", {})).get("pass", -1)
print("loop2" if score("v41_arm3_loop2") > score("v41_arm4_loop3_cd03") else "loop3_cd03")
PYBEST
)
log "64k priority order: Stock T=1 -> v4.1 best ($FIRST_LOOP) -> Published R5-A@300 -> v4.1 other -> 1-Pass Same-LoRA"

run_64k_arm "v41_64k_stock_t1"      "v41_arm1_stock_t1"     1 0 0 0 0.0 prev ""               "$SUITE_64K" 8
if [ "$FIRST_LOOP" = "loop2" ]; then
  run_64k_arm "v41_64k_loop2"       "v41_arm3_loop2"        2 0 0 0 0.0 prev "$CK"            "$SUITE_64K" 8
else
  run_64k_arm "v41_64k_loop3_cd03"  "v41_arm4_loop3_cd03"   3 0 0 0 0.3 prev "$CK"            "$SUITE_64K" 8
fi
if [ -f "$W/ckpt_r5a300/loop.json" ]; then
  run_64k_arm "pub_r5a300_64k_loop2" "pub_r5a300_loop2"     2 0 0 0 0.0 prev "$W/ckpt_r5a300" "$SUITE_64K" 8
fi
if [ "$FIRST_LOOP" = "loop2" ]; then
  run_64k_arm "v41_64k_loop3_cd03"  "v41_arm4_loop3_cd03"   3 0 0 0 0.3 prev "$CK"            "$SUITE_64K" 8
else
  run_64k_arm "v41_64k_loop2"       "v41_arm3_loop2"        2 0 0 0 0.0 prev "$CK"            "$SUITE_64K" 8
fi
run_64k_arm "v41_64k_same_lora_t1"    "v41_arm2_same_lora_t1"    1 1 0 0 0.0 prev "$CK"            "$SUITE_64K" 8
run_64k_arm "v41_64k_anchor_only_t2"  "v41_arm2b_anchor_only_t2" 2 0 0 1 0.0 prev "$CK"            "$SUITE_64K" 8

stop_server
write_64k_summary
log "ALL 64K UNCAPPED ARMS COMPLETE!"
