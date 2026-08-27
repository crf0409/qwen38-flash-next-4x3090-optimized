# Qwen3.8 Flash Next Optimized Deployment on 4× RTX 3090

[中文](README.md) | [English](README_EN.md)

This repository packages the deployment code, local backend adaptations, performance
experiments, logs, and OpenCode integration for running Qwen3.8 Flash Next on four
24 GiB RTX 3090 GPUs. The production configuration uses llama.cpp with UD-Q3_K_XL,
a 262,144-token context window, and text/image input.

Model weights and build artifacts are deliberately not committed. The local bundle points
to resources in its parent workspace, keeping the repository at roughly 24 MiB instead of
duplicating nearly 100 GiB of weights.

## Production configuration

- 4 × RTX 3090 24 GiB with a `10,13,12,13` layer split.
- The 26.82 GiB PLE/N-gram embedding is split into `4,4,4,4` heads across the GPUs.
- Q4_0 KV cache, 262,144-token context, batch 2048, and ubatch 512.
- BF16 multimodal projector on CUDA0 with at least 1,024 visual tokens per image.
- A custom CUDA `GET_ROWS` path for IQ4_NL rows with 160 elements.
- Reusable QSA/PLE graph inputs with CUDA Graph enabled.
- A systemd service with swap disabled and automatic restart on failure.

Measured performance:

| Workload | Prefill | Generation | Model time |
| --- | ---: | ---: | ---: |
| 48-token prompt + 256 generated tokens | 121.9–122.5 tok/s | 53.9 tok/s | 5.12 s |
| 16,048-token prompt + 128 generated tokens | 793.1 tok/s | 39.05 tok/s | 23.49 s |
| 1,108-token image request + 133 generated tokens | 487.8 tok/s | 54.5 tok/s | 4.69 s |

After a representative workload, service RAM usage dropped from roughly 45.43 GB to
3.96 GB. During the fixed short/long benchmark, block-device reads, major page faults,
swap-ins, and swap-outs all increased by zero. Peak GPU memory was approximately
23.51/23.95/23.00/23.91 GiB.

## Quick start

Run in the foreground:

```bash
./run-server.sh
```

Run as a transient systemd service:

```bash
./start-service.sh
./status.sh
./stop-service.sh
```

Install the persistent systemd unit:

```bash
./install-systemd-service.sh
```

Run text, image, and CUDA regression tests:

```bash
./benchmark.sh short
./benchmark.sh long
./tests/test-multimodal.sh /absolute/path/to/image.jpg
./tests/test-custom-cuda.sh
```

## Repository layout

```text
.
├── run-server.sh                 # Production llama-server configuration
├── start-service.sh              # Transient systemd launcher
├── install-systemd-service.sh    # Persistent systemd installer
├── stop-service.sh
├── status.sh
├── benchmark.sh
├── config/                       # Runtime and OpenCode configuration
├── docs/                         # Architecture, experiments, build, and artifacts
├── external/                     # Local external-resource notes; links are not committed
├── logs/                         # Final, llama.cpp, SGLang, and download logs
├── patches/                      # Complete diffs for both upstream repositories
├── scripts/reference/            # Original deployment and experiment scripts
├── source-snapshots/             # Full snapshots of every modified source file
├── systemd/                      # Persistent service unit
├── third-party-licenses/         # Upstream llama.cpp and SGLang licenses
└── tests/                        # Multimodal and custom CUDA regression tests
```

## Important limits

The default configuration intentionally pushes VRAM utilization close to the hardware
limit. GPU1 and GPU3 may have only about 180–400 MiB free in a steady workload. Do not
start another CUDA workload while the model server is running. To reserve more headroom,
set `LLAMA_QWEN4EXP_PLE_GPU_SPLIT=3,4,4,4`; this moves one approximately 1.72 GiB PLE
head back to the CPU and reintroduces some host access.

The patches are based on:

- llama.cpp-qwen38: `6c5afc86ae84448ae4d744e357017e2c490ad9c3`
- sglang-qwen38flashnext-local: `73a255206f916366c8d26d4022f82ddfb0ab558d`

Documentation:

- [Hardware and before/after performance](docs/HARDWARE_AND_PERFORMANCE_EN.md)
- [Chinese hardware and performance report](docs/HARDWARE_AND_PERFORMANCE.md)
- [Build and patch reproduction](docs/BUILD_AND_PATCH.md)
- [Experiment report](docs/EXPERIMENT_REPORT.md)
- [Artifact inventory](docs/ARTIFACTS.md)
- [OpenCode configuration](docs/OPENCODE.md)
- [Third-party notices](THIRD_PARTY_NOTICES.md)
