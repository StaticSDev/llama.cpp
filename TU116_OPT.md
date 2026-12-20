# TU116 (`GTX 1660 SUPER`) Prefill & MoE Optimization Notes

Fork of `ggml-org/llama.cpp` focused on squeezing maximum **prefill (PP)** and **generation (TG)** speed for **`Qwen4-35B-A3B`** on **NVIDIA Turing TU116 GPUs without Tensor Cores** (specifically GTX 1660 SUPER 6 GB).

## Target Hardware & Model

- **GPU:** NVIDIA GeForce GTX 1660 SUPER (TU116, `sm_75`, **no Tensor Cores**, 6 GB GDDR6, PCIe 3.0 x8, PL 150 W)
- **CPU:** AMD Ryzen 5 3600 (6 cores / 12 threads, Zen 2, AVX2+FMA)
- **RAM:** 24 GB DDR4 (8+8+8 Flex Mode; upgraded from 16 GB to eliminate `mmap` SSD thrashing)
- **Model:** `Qwen4-35B-A3B-UD-pleQ2_0-expsQ2K.gguf` (18.1 GiB)
  - Source: `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q2_K_XL`, 26.4 GiB)
  - `per_layer_token_embd.weight` requantized `iq4_nl` -> **`q2_0`** (~11 GB -> ~3.3 GB)
  - `blk.*.ffn_(gate|up|down)_exps.weight` requantized -> **`q2_k`** (+28% faster than `IQ2_M` on GPU)
  - All other tensors (`attention`, `SSM`, `shexp`, `hc_*`, `nextn`, `output.weight`) preserved at high precision (`q8_0`/`q6_K`/`q5_K`/`q4_K`/`iq4_nl`)

## Results So Far

| Configuration | Prefill (PP) | Generation (TG) | Notes |
|---|---|---|---|
| Baseline (`-ngl 0`, `build-up`, 16 GB RAM) | ~192 tok/s | ~9.5 tok/s | 411 CPU↔GPU splits + `cuStreamSynchronize` ping-pong |
| `-ngl 99 -cmoe -ub 4096` (`build-up`) | 264.8 tok/s | — | Removed CPU↔GPU ping-pong; `Q2_K` +28% over `IQ2_M` (206.8) |
| **`build-pascal-mmq` (`GGML_CUDA_TU116_DP4A`)** | **572–593 tok/s** | **30.4–31.7 tok/s** | Native `pascal_dp4a` MMQ path on TU116 + `-ncmoe 34..36`, PL 150 W |
| **`UD-pleQ2_0-expsQ2K` + 24 GB RAM (warm)** | **631–658 tok/s** | **30.6–33.2 tok/s** | 5k prompt, 64k ctx; zero SSD thrashing |
| Real 21k prompt ("Harry Potter", cold page-in) | 316.1 tok/s | 24.9 tok/s | First pass paged in +4.8 GB rare experts/`ple` + O(N²) attention |

## What Was Changed in This Branch

1. **`ggml/src/ggml-cuda/common.cuh`, `ggml/src/ggml-cuda/common-arch.cuh` & `ggml/src/ggml-cuda/mmq-config.cuh` — `GGML_CUDA_TU116_DP4A`:**
   - CUDA 13.4 dropped `compute_61`, so the standard `CMAKE_CUDA_ARCHITECTURES=61-virtual` workaround no longer compiles.
   - Added compile-time guard `GGML_CUDA_TU116_DP4A` to disable `TURING_MMA_AVAILABLE` / `config_ampere` and force `ggml_cuda_mmq_get_config_pascal_dp4a` on `sm_75` (TU116 without Tensor Cores).
   - Tested `I=128` for `Q2_K J=64` in `mmq-config-pascal-dp4a.cuh` — regressed to 411.5 tok/s due to lower SM occupancy, reverted to `I=64`.
2. **Diagnostic / experimental CPU changes (already present in working tree):**
   - `ggml/src/ggml-cpu/ggml-cpu.c`: `GGML_OP_TIME=1` per-op and graph wall timing + `GGML_DBG_NTH` thread check.
   - `ggml/src/ggml-cpu/ops.cpp`: `GGML_SSM_ABLATE` hook and `ssm_scan` loop reordering experiment.
   - Other local working tree edits preserved from `llama-upstream` (`arch/x86/quants.c`, `llama-arch.*`, `llama-model*`, `llama-quant.cpp`, `llama-vocab.cpp`, `models/inkling2-loop.cpp`, `models/models.h`).

## Build & Run

```bash
cmake -S . -B build-pascal-mmq -G Ninja \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DGGML_CUDA_FORCE_MMQ=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_FLAGS="-DGGML_CUDA_TU116_DP4A" \
  -DCMAKE_CXX_FLAGS="-DGGML_CUDA_TU116_DP4A"

cmake --build build-pascal-mmq --target llama-server -j 10
```

Run (`64k` context, 6 GB VRAM, 6 physical CPU cores):

```bash
sudo nvidia-smi -pl 150
./build-pascal-mmq/bin/llama-server \
  -m /path/to/Qwen4-35B-A3B-UD-pleQ2_0-expsQ2K.gguf \
  --alias qwen4-35b --host 127.0.0.1 --port 8080 \
  -ngl 99 --n-cpu-moe 36 --load-mode mmap \
  -c 65536 --cache-type-k q4_0 --cache-type-v q4_0 \
  -fa on -np 1 -t 6 -tb 6 -b 4096 -ub 2048 \
  --poll 100 --jinja --spec-type none
```

*(Use `--spec-type ngram-simple` for coding/repetitive tasks; `--spec-type none` is smoother for prose/dialogue where draft acceptance is low.)*

## Planned `ggml-cuda` Optimizations (Roadmap)

During prefill on `build-pascal-mmq`, `nvidia-smi` reports **`utilization.gpu = 99–100%`** and **`utilization.memory = 33–36%`**, meaning the kernel is **instruction/ALU-bound** (unpack + `dp4a`), not VRAM-bandwidth-bound.

1. **`mmq-config-pascal-dp4a.cuh` tile sweep for `Q2_K` on TU116 (+5–15% target):**
   - Current configs were tuned for Pascal (`sm_61`), not TU116 (`sm_75`, 22 SMs, 64 KB shared mem/SM).
   - Sweep `nthreads=128/256`, `occupancy=2/3/4`, `I=32/64`, `stream_k=true/false`, and `J=16/24/32/48/64` (fast rebuild of only `mmq-instance-q2_k.cu`).
2. **`Q2_K` microkernel tuning for Turing concurrent INT32/FP32 issue (+5–20% target):**
   - Unlike Pascal, Turing can issue INT32 and FP32 instructions concurrently.
   - Reorder `load_tiles_q2_K` / `vec_dot_q2_K_q8_1` to overlap bit-unpacking, scales/mins, `__dp4a`, and FP32 accumulation while reducing register pressure on `sm_75`.
3. **Double-buffered PCIe offload for MoE experts (`op_offload`):**
   - Use a pinned staging buffer + async CUDA copy stream so layer `N+1` expert weights transfer over PCIe 3.0 x8 while the GPU computes layer `N`.
4. **Long-context attention (20k–64k):**
   - Profile and optimize `FLASH_ATTN_EXT` and `LIGHTNING_INDEXER` on `sm_75` without Tensor Cores to reduce the prefill drop between 5k (~630–658 tok/s) and 21k+ (~316–400 tok/s).
