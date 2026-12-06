# DeepSeek-V4.1 Looped Reasoning (`v4.1` Open-Channel & `R5-A`) — 1-Command Installer & 6-Arm Eval Kit

Drop-in recurrent depth (`~33M` params, `~126 MiB` FP32 / `~66 MB` BF16, `0.006%` of `552B`, looping 12 middle layers `L24–35` with `L36–37` coda and frozen `L38–39` readout — weights on Hugging Face at **[`sliderforthewin/Looped-DeepSeek-V4.1-Flash`](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash)**) for **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** across three open-source engines:
- **NVIDIA CUDA (`4× >=94 GB` GPUs like `RTX PRO 6000 96GB` / `H100 NVL` / `H200`, `8× 80 GB H100`, or Merged `DGX Sparks`)** — powered by **[`vLLM`](https://github.com/vllm-project/vllm)** (`>= 0.34.1rc1` nightly, `MXFP4` MoE + `FP8` MLA KV cache + **`FULL_DECODE_ONLY` CUDA Graphs** + **fused BF16 Tensor-Core `addmm` LoRA hooks** (`52 -> 13` kernels/layer): `57.6+ tok/s` cold 1-seq / `685–1,136 tok/s` batch) via our zero-fork `dsv41_loop` plugin.
- **Apple Silicon Macs (`64 GB+` recommended, or an adventurous `48 GB` Mac — `macOS 26.2+`)** — powered by **[`sushi`](https://github.com/beamivalice/sushi)** (`STQ-1.75bpw` & `STQ-2.7bpw` packs by `beamster`, streaming routed experts + Engram tables from NVMe SSD; see [`beamivalice/sushi#280`](https://github.com/beamivalice/sushi/pull/280)).
- **2× NVIDIA DGX Sparks (`2× 128 GB` unified memory, ConnectX-7 RoCE TP=2)** — community **[`TensorFold`](https://github.com/ashhart/TensorFold)** native Zig/CUDA recipe ([`Mikehutu/Looped-DeepSeek-v4.1-Flash-2x-DGX-Sparks`](https://github.com/Mikehutu/Looped-DeepSeek-v4.1-Flash-2x-DGX-Sparks)) running `EXL3 2.9-bpw` with adaptive `effort_think` (`</think>` gearshift), fused cuBLAS BF16 Tensor-Core LoRA (`42 -> 14` GEMMs/layer), EXL3-calibrated `LoopCD` (`ω=0.15`), and the full `1M` context window (`90.6%` `lcb53` @ `64k`, `52.6%` `Agentic19`, `48–52 tok/s` looped / `87 tok/s` post-`</think>`).

---

## Headline Same-Engine 6-Arm Full-Precision Results (`LiveCodeBench v6` `lcb53` = `45` Hard + `8` Medium)

Raw summaries and per-suite benchmark scripts (`lcb_eval.py`, `agentic_tool_eval.py`, `lcb53.txt`, `hard45.txt`, `hard20_disjoint.txt`) are in [`bench_data/`](bench_data/).

| Arm (`vLLM` + `FULL_DECODE_ONLY` CUDA Graphs) | `lcb53` (`32k`) | `hard45` (`32k`) | **`lcb53` (`64k` Uncapped)** | **`hard45` (`64k` Uncapped)** | **`hard20_disjoint` (`64k`)** | **Mean / Median Tok (`64k`)** | **`Agentic19` Repo Fixes** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **1. Stock Base (`T=1`, no LoRA)** | `79.2%` (`42/53`) | `75.6%` (`34/45`) | `88.7%` (`47/53`) | `86.7%` (`39/45`) | `80.0%` (`16/20`) | `18,121` / `16,413` | `15.8%` (`3/19`) |
| **2. `1-Pass Same-LoRA` (`T=1`, `DSV41_LOOP_CONTROL_T1=1`)** | `75.5%` (`40/53`) | `71.1%` (`32/45`) | `84.9%` (`45/53`) | `82.2%` (`37/45`) | `80.0%` (`16/20`) | `14,852` / `10,752` | `21.1%` (`4/19`) |
| **3. `Anchor-Only` (`T=2`, `DSV41_LOOP_ANCHOR_ONLY=1`)** | `77.4%` (`41/53`) | `73.3%` (`33/45`) | `83.0%` (`44/53`) | `80.0%` (`36/45`) | `80.0%` (`16/20`) | `15,416` / `12,030` | `42.1%` (`8/19`) |
| **4. Published `R5-A@300` (`T=2`)** | `79.2%` (`42/53`) | `75.6%` (`34/45`) | `81.1%` (`43/53`) | `77.8%` (`35/45`) | `80.0%` (`16/20`) | `14,086` / `11,434` | **`52.6%` (`10/19`)** |
| **5. `v4.1` Looped (`T=2`, `ω=0.0`)** | `81.1%` (`43/53`) | `77.8%` (`35/45`) | `86.8%` (`46/53`) | `84.4%` (`38/45`) | `85.0%` (`17/20`) | `14,350` / `12,195` | `31.6%` (`6/19`) |
| **6. `v4.1` Looped (`T=3 + LoopCD ω=0.3`)** | **`84.9%` (`45/53`)** | **`82.2%` (`37/45`)** | **`90.6%` (`48/53`)** | **`88.9%` (`40/45`)** | **`90.0%` (`18/20`)** | **`14,014` / `10,282` (`-37.4%`)** | `26.3%` (`5/19`) |

---

## 0A. One-Command NVIDIA CUDA (`vLLM`) Installer (`4× >=94 GB` or `8× 80 GB` GPUs)

Inside a Python environment with `vLLM >= 0.34.1rc1` (`uv pip install --pre vllm --extra-index-url https://wheels.vllm.ai/nightly "huggingface_hub[hf_xet]"`):

```bash
curl -fsSL https://raw.githubusercontent.com/jasontitus/dsv41-loop-eval/main/install_cuda.sh | bash
```

Downloads `sliderforthewin/Looped-DeepSeek-V4.1-Flash` (`v41-000060` + `r5a-000300` + `vllm_loop`), registers `dsv41_loop`, reuses any cached `deepseek-ai/DeepSeek-V4.1-Flash-1017` snapshot (`0 GB` re-downloaded), auto-selects Engram `cpu_offload` vs `disk_offload`, enables **`FULL_DECODE_ONLY` CUDA Graphs** (`unset PYTORCH_CUDA_ALLOC_CONF`), and launches `~/.local/bin/dsv41-vllm-serve` (`depth=3`, `omega=0.3`, `ref=prev`) on `:8000/v1`.

---

## 0B. One-Command Apple Silicon Mac Installer (`macOS 26.2+`, `64 GB+` Recommended / `48 GB` Adventurous)

```bash
curl -fsSL https://raw.githubusercontent.com/jasontitus/dsv41-loop-eval/main/install_mac.sh | bash
```

- **Zero Re-Downloading:** Automatically detects and reuses any existing `STQ-1.75bpw` or `STQ-2.7bpw` pack in `~/.sushi/models/beamster/...`, `~/.sushi/models/...`, `~/.cache/huggingface/hub/...`, or custom `STQ_PACK_DIR=/path` with **`0 GB` re-downloaded**.
- **Disk Footprint & External SSD Support:** If weights aren't cached yet, `STQ-1.75bpw` needs **`~330 GiB` free on NVMe** (`~120 GiB` `1.75-bit` transformer + `189 GiB` NVMe-streamed Engram lookup tables, which use `0 GB` of RAM; `~450 GiB` for `STQ-2.7bpw`). On `512 GB`-SSD laptops, store weights on an external Thunderbolt/USB4 SSD via:
  ```bash
  STQ_PACK_DIR=/Volumes/<YourDrive>/dsv41-stq curl -fsSL https://raw.githubusercontent.com/jasontitus/dsv41-loop-eval/main/install_mac.sh | bash
  ```

---

## 0C. Two-Node NVIDIA DGX Spark (`TensorFold` EXL3 `2.9-bpw`, Community Recipe)

For a **2× DGX Spark** cluster (`2× 128 GB` unified memory over ConnectX-7 RoCE) where full-precision `MXFP4` weights don't fit without 4× GPUs, see the turnkey native Zig/CUDA TensorFold recipe at **[`Mikehutu/Looped-DeepSeek-v4.1-Flash-2x-DGX-Sparks`](https://github.com/Mikehutu/Looped-DeepSeek-v4.1-Flash-2x-DGX-Sparks)**:

```bash
git clone https://github.com/Mikehutu/Looped-DeepSeek-v4.1-Flash-2x-DGX-Sparks.git
cd Looped-DeepSeek-v4.1-Flash-2x-DGX-Sparks
WORKER=user@<rank1-ip> ./start.sh
```

Supports `R5-A@300` (`T=2`, default), `v41-000060` (`T=3` / `T=2`), and `stock` (`T=1`) presets, adaptive `effort_think` (`</think>` gearshift), lossless DSpark speculative decoding, and includes full `lcb53` @ `64k` (`48/53`, `90.6%`) and `Agentic19` (`10/19`, `52.6%`) JSON receipts.

---

## 1. Run Reproducible `LiveCodeBench v6` (`lcb53` @ `32k` / `64k`) & `Agentic19` Benchmarks

```bash
# Multi-turn 19-task repo bugfix & tool-calling suite (self-test first, then evaluate):
python3 bench_data/agentic_tool_eval.py --self-test
python3 bench_data/agentic_tool_eval.py --server http://127.0.0.1:8000 --arm v41_loop3_cd03 --max-turns 8 --max-tokens 8192 --concurrency 19 --out results/agentic19

# LiveCodeBench v6 53-problem suite (45 Hard + 8 Medium) at 32k or 64k uncapped:
python3 bench_data/lcb_eval.py --server http://127.0.0.1:8000 --problems <path/to/test6.jsonl> --ids bench_data/lcb53.txt --arm v41_loop3_cd03 --effort high --max-tokens 65536 --concurrency 28 --out results/lcb53_64k
```

---

## 2. Credits & Upstream Inspiration

- **Trainer Lineage:** [`jasontitus/mlx-stq-trainer`](https://github.com/jasontitus/mlx-stq-trainer) evolved from **[`UnstableLlama/exl3-qlora`](https://github.com/UnstableLlama/exl3-qlora)** (`068f586c`), originally built on **Turboderp's [`ExLlamaV3`](https://github.com/turboderp-org/exllamav3)** trellis quantization codebooks and Hadamard QLoRA math.
- **Apple Silicon Inference & Packs:** Powered by **[`beamivalice/sushi`](https://github.com/beamivalice/sushi)** ([PR `#280`](https://github.com/beamivalice/sushi/pull/280)), **`beamster`**'s `STQ-1.75bpw` and `STQ-2.7bpw` Hugging Face packs, and **LoopCD** ([`arXiv:2610.02185`](https://arxiv.org/abs/2610.02185)).
- **CUDA Full-Precision Inference:** Powered by **[`vLLM`](https://github.com/vllm-project/vllm)** via the drop-in `dsv41_loop` plugin.
