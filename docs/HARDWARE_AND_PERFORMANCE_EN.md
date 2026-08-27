# Local Hardware and Qwen3.8 Flash Next Performance Before and After Optimization

[中文版](HARDWARE_AND_PERFORMANCE.md) | [English version](HARDWARE_AND_PERFORMANCE_EN.md)

This document records the local Qwen3.8 Flash Next deployment environment, benchmark
methodology, source-level optimizations, and fixed before/after results measured on
2026-08-27. All comparable figures came from the same machine, GGUF model, and
`llama-server` timing logs.

## 1. Hardware

### CPU and NUMA

| Item | Configuration |
| --- | --- |
| CPUs | 2 × Intel Xeon Silver 4210R @ 2.40 GHz |
| Per socket | 10 cores / 20 threads |
| Total | 20 physical cores / 40 logical CPUs |
| NUMA nodes | 2 |
| NUMA0 CPUs | 0-9, 20-29 |
| NUMA1 CPUs | 10-19, 30-39 |

### GPUs

| GPU | Model | VRAM | NUMA | Closest GPU |
| --- | --- | ---: | ---: | --- |
| GPU0 | NVIDIA GeForce RTX 3090 | 24 GiB | 0 | GPU1 (`NODE`) |
| GPU1 | NVIDIA GeForce RTX 3090 | 24 GiB | 0 | GPU0 (`NODE`) |
| GPU2 | NVIDIA GeForce RTX 3090 | 24 GiB | 1 | GPU3 (`NODE`) |
| GPU3 | NVIDIA GeForce RTX 3090 | 24 GiB | 1 | GPU2 (`NODE`) |

The system has 96 GiB of aggregate VRAM and a 350 W power limit per card. There is no
NVLink and CUDA peer-to-peer access is unavailable. Communication between GPU0/1 and
GPU2/3 also crosses the CPU NUMA interconnect. Consequently, a single-token layer-split
decode traverses GPUs sequentially rather than saturating all four cards simultaneously.

### Memory and storage

| Item | Configuration |
| --- | --- |
| Physical RAM | 125 GiB visible (128 GB class) |
| System swap | 127 GiB; the model service enforces `MemorySwapMax=0` |
| Workspace filesystem | `/dev/sdf1`, ext4, 7.3 TiB |
| Free space at test time | Approximately 177 GiB |
| Additional array | 2 × 1.8 TiB RAID0 mounted at `/home/siton02/md0` |

The no-swap policy applies only to the model's systemd cgroup. Swap used by unrelated
system processes must not be confused with model-weight swapping.

## 2. Software stack

| Component | Version/configuration |
| --- | --- |
| OS | Ubuntu 24.04.3 LTS |
| Kernel | 6.17.0-40-generic |
| NVIDIA driver | 580.126.09 |
| CUDA toolkit | 12.4.131 |
| GCC | 13.3.0 |
| CMake | 3.28.3 |
| CUDA architecture | SM 86 |
| OpenCode | 1.18.23 |
| llama.cpp base | `6c5afc86ae84448ae4d744e357017e2c490ad9c3` |
| Build | Release, CUDA, CUDA Graph, native CPU, CURL disabled |

## 3. Model and production parameters

| Item | Final value |
| --- | --- |
| Main model | `Qwen3.8-Flash-Next-UD-Q3_K_XL` |
| Main-model size | 89,986,353,824 bytes (about 83.81 GiB) |
| Vision projector | BF16 mmproj (about 865.5 MiB) |
| API context | 262,144 tokens |
| Parallel slots | 1 |
| Batch / ubatch | 2048 / 512 |
| KV cache | Q4_0 / Q4_0 |
| Layer split | `10,13,12,13` |
| PLE/N-gram split | `4,4,4,4` heads |
| mmproj device | CUDA0 |
| Minimum image tokens | 1,024 |

The 26.82 GiB `per_layer_token_embd.weight` tensor contains 16 PLE heads, or roughly
1.72 GiB per head. The final implementation creates four GPU buffers of about 6.87 GiB
each, keeping every head in VRAM and eliminating full-weight host gathers during decode.

## 4. Baseline limitations

The first stable configuration kept PLE on the CPU and offloaded the remaining model
layers to four GPUs:

- Each GPU used only about 17.2–17.3 GiB, with visibly low board power.
- Service RAM reached approximately 43–45 GiB after a long request.
- Decode throughput was about 40 tokens/s.
- The official Qwen3.8 branch lacked reusable QSA/PLE graph inputs, preventing persistent
  CUDA Graph reuse during decode.
- A naive GPU PLE split was still extremely slow because IQ4_NL rows have width 160 while
  the old CUDA `GET_ROWS` path required 256 alignment. The scheduler copied multi-GiB
  weights back to the host.

## 5. Implemented optimizations

### 5.1 Head-wise PLE placement

The Qwen3.8 loader now parses `LLAMA_QWEN4EXP_PLE_GPU_SPLIT`, slices the 16 PLE heads by
contiguous row ranges, and copies them to selected GPUs. Each device executes local
`GET_ROWS`; only the small embedding results are concatenated.

### 5.2 CUDA support for 160-element IQ4_NL rows

A 32-value IQ4_NL dequantization path was added, extending CUDA `GET_ROWS` support from
`ne0 % 256 == 0` to `ne0 % 32 == 0`. Four regression cases pass for `n=160`, covering
batch sizes 1 and 7 as well as regular and view tensors.

### 5.3 Reusable QSA/PLE inputs and CUDA Graph

Strict shape/cache validation and `can_reuse()` implementations were added for QSA and
PLE graph inputs. Production logs confirm continuous graph reuse across decode steps,
substantially reducing per-token launch and scheduling overhead.

### 5.4 Memory, KV, and multimodal layout

- Q8_0 KV was replaced by Q4_0 to make room for full-GPU PLE and the 262K context.
- The `10,13,12,13` layer split leaves GPU0 enough room for the BF16 projector.
- The projector runs on CUDA0 with at least 1,024 visual tokens; real JPEG and OpenCode
  CLI tests pass.
- Weights use mmap without mlock. Once copied to VRAM, inference does not reread them.
- The systemd service disables swap and restarts automatically after failure.

## 6. Fixed benchmark methodology

The short benchmark uses a unique 48-token Chinese prompt, forces 256 generated tokens,
and sets `ignore_eos=true`. The long benchmark uses a unique 16,048-token prompt and
forces 128 generated tokens. A new tag is included on every run to prevent a full prompt
cache hit. The image test uses a real JPEG and verifies recognition of the 1969-07-21
New York Times Moon-landing front page.

## 7. Before/after results

### 7.1 Short request: 48 input tokens + 256 generated tokens

| Metric | Before | After | Change |
| --- | ---: | ---: | ---: |
| Prefill throughput | 119.67 tok/s | 121.85–122.52 tok/s | About **+2.1%** |
| Generation throughput | 40.27 tok/s | 53.90–53.91 tok/s | About **+33.9%** |
| Model time | 6.73 s | 5.12 s | About **-23.9%** |

### 7.2 Long request: 16,048 input tokens + 128 generated tokens

| Metric | Before | After | Change |
| --- | ---: | ---: | ---: |
| Prefill throughput | 800.46 tok/s | 793.10 tok/s | **-0.9%** |
| Generation throughput | 31.56 tok/s | 39.05 tok/s | **+23.7%** |
| Model time | 24.07 s | 23.49 s | **-2.4%** |

The long-request end-to-end gain is smaller because roughly 20 seconds are spent in the
16K prefill, which was already GPU compute-bound. The main improvements target iterative
decode and host-memory traffic.

### 7.3 RAM, VRAM, and I/O

| Metric | Before | After | Change |
| --- | ---: | ---: | ---: |
| Service RAM after workload | About 45.43 GB | About 3.96 GB | About **-91.3%** |
| VRAM per GPU | About 17.3 GiB | About 23.0–23.95 GiB | Main weights intentionally moved to GPU |
| Service swap | 0 | 0 | Remains zero |
| Block-device reads during fixed benchmark | Not isolated | 0 bytes | No inference-time weight reads |
| Major-fault increase | Not isolated | 0 | No disk-backed faults |

Immediately after startup, before prompt/checkpoint caches grow, service `MemoryCurrent`
is about 0.8 GB. It rises toward 4 GB after requests because of prompt caches, checkpoints,
and ordinary runtime state—not because the 26.82 GiB PLE moved back to RAM.

### 7.4 Multimodal and OpenCode

There was no stable multimodal baseline, so only optimized results are reported:

| Workload | Prefill | Generation | Model time |
| --- | ---: | ---: | ---: |
| 1,108-token direct image API | 487.77 tok/s | 54.50 tok/s | 4.69 s |
| 8,573-token cold OpenCode image request | 795.95 tok/s | 44.54 tok/s | 13.82 s |

The OpenCode call contains roughly 8K agent/system tokens, resulting in 18.22 seconds of
CLI wall time. Passing `--title` avoids an additional model request for automatic session
title generation.

## 8. Interpreting the gains

- The approximately 34% short-decode improvement is primarily due to reusable QSA/PLE
  graph inputs and CUDA Graph.
- Full-GPU PLE reduces service RAM pressure from roughly 45 GB to roughly 4 GB and removes
  host gather/page-fault risk. It also improves generation after a long context.
- Q4 KV is the trade-off required to fit a 262K context, all PLE heads, and mmproj into
  96 GiB of total VRAM.
- Prefill does not materially improve because it was already matrix-compute-bound; the
  observed -0.9% is normal variation/layout cost.
- Without NVLink/P2P, PCIe and cross-NUMA communication remain the dominant hardware limit
  for further single-stream layer-split improvements.

## 9. Final service

```text
Base URL: http://127.0.0.1:30000/v1
Model: qwen3.8-flash-next-q3
Context: 262144
Modalities: text, image
```

The production configuration is intentionally close to the VRAM limit. GPU1/GPU3 may
have only 180–400 MiB free under a representative workload. Avoid starting another CUDA
application concurrently. If headroom is required, use a `3,4,4,4` PLE split to move one
approximately 1.72 GiB head back to CPU, at the cost of partial host access.
