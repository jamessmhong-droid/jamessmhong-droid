# James Hong (`jamessmhong-droid`)

Building practical AI-powered operational systems and optimizing local large-scale MoE inference on heterogeneous multi-GPU Linux workstations.

### Focus
- **Local MoE Inference & Multi-GPU Execution:** Running and benchmarking `670B+` / sparse MoE + Engram architectures (`DeepSeek-V4.1-Flash`, `Qwen4-35B-A3B`) across mixed NVIDIA architectures (`Blackwell sm_120` + `Ampere sm_86` peer tiers, zero-spill 256 GB host RAM tiers).
- **Model Packaging & Precision Integrity:** Lossless GGUF → `.basalt` format conversion, 0-ULP `Q4_K → Q5_K` Engram table widening, and exact native `F32` / `BF16` tensor restoration from official release checkpoints.
- **Applied AI Tooling:** End-to-end operational ledger systems and marketplace analytics dashboards built with AI-native engineering workflows.

### Upstream Contributions — [`jesdga95/basalt`](https://github.com/jesdga95/basalt)
- **PR [`#2681`](https://github.com/jesdga95/basalt/pull/2681):** `kernels: gate sm_90+ 2304x1152 stream expert stages per device` — fixes `NVFP4`/`MXFP8` `__trap()` faults on pre-`sm_90` peer GPUs (`-DPEER_ADA=ON` / `-DPEER_AMPERE=ON`).
- **PR [`#1819`](https://github.com/jesdga95/basalt/pull/1819):** `community: add Qwen4-35B-A3B RTX 5070 Ti run` *(merged)*.
- **Upstream Bug Reports & Diagnostics:** [`#2686`](https://github.com/jesdga95/basalt/issues/2686) (Windows CI `WinError 206` cmdline overflow — *resolved*), [`#2680`](https://github.com/jesdga95/basalt/issues/2680) (pre-`sm_90` peer stream dispatch), [`#1817`](https://github.com/jesdga95/basalt/issues/1817) (slot-0 long-prompt admission preemption — *resolved*), [`#1389`](https://github.com/jesdga95/basalt/issues/1389) & [`#1388`](https://github.com/jesdga95/basalt/issues/1388) (batch decode window scheduling & wide-chunk resume — *resolved*).

### Releases & Toolkits
- **Hugging Face Models:** [**`huggingface.co/jamessmhong`**](https://huggingface.co/jamessmhong) — [`DeepSeek-V4.1-Flash-1214-Basalt`](https://huggingface.co/jamessmhong/DeepSeek-V4.1-Flash-1214-Basalt) (verified single-file `.basalt` pack for 256 GB RAM systems).
- **Toolkit & Benchmarks:** [**`jamessmhong-droid/basalt-deepseek-kit`**](https://github.com/jamessmhong-droid/basalt-deepseek-kit) — 0-ULP Engram widener, official `F32`/`BF16` tensor splicer, `DSpark` `Q8_0` drafter converter, and deterministic `temperature=0` AIME + algorithms evaluation suite.
