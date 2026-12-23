# James Hong (`jamessmhong-droid`)

Building practical AI-powered operational systems, agent safety tooling, and high-throughput local MoE inference setups across heterogeneous multi-GPU Linux workstations.

### Focus
- **Local MoE Inference & Multi-GPU Execution:** Running and benchmarking large sparse MoE, hybrid DeltaProduct/SDSA, and Engram architectures (`DeepSeek-V4.1-Flash`, `Mistral-5-Nano` 1M-ctx, `Qwen4-35B-A3B`) across mixed NVIDIA GPUs (`Blackwell sm_120` + `Ampere sm_86` peer tiers, zero-spill 256 GB host RAM tiers).
- **Model Packaging & Precision Integrity:** Lossless GGUF / checkpoint → `.basalt` conversion, 0-ULP `Q4_K → Q5_K` Engram table widening, and exact native `F32` / `BF16` tensor restoration from official release checkpoints.
- **Agent Infrastructure & Applied AI:** Zero-dependency cross-platform safety & resource guardrails for autonomous coding agents, computer-vision sports pipelines, and AI-native operational systems.

### Upstream Contributions — [`jesdga95/basalt`](https://github.com/jesdga95/basalt)
- **PR [`#3584`](https://github.com/jesdga95/basalt/pull/3584):** `mistral5, serve: report KV memory and reclaim expert copies on KV trim and idle expiry` — wires Mistral 5 into per-card KV memory accounting and reclaims closed expert-tier slots on KV pool trim and idle conversation expiry *(merged — credited in Basalt [v0.11.0](https://github.com/jesdga95/basalt/releases/tag/v0.11.0))*.
- **PR [`#2681`](https://github.com/jesdga95/basalt/pull/2681):** `kernels, build: gate sm_90+ PDL and stream expert kernels per device for PEER_ADA / PEER_AMPERE` — fixes `sm_90+` kernel faults on Ada/Ampere peer GPUs *(merged — credited in Basalt [v0.9.0](https://github.com/jesdga95/basalt/releases/tag/v0.9.0))*.
- **PR [`#1819`](https://github.com/jesdga95/basalt/pull/1819):** `community: add Qwen4-35B-A3B RTX 5070 Ti run` *(merged)*.
- **Upstream Bug Reports & Diagnostics:** [`#2686`](https://github.com/jesdga95/basalt/issues/2686) (Windows CI `WinError 206` cmdline overflow — *resolved*), [`#2680`](https://github.com/jesdga95/basalt/issues/2680) (pre-`sm_90` peer stream dispatch — *resolved in v0.9.0*), [`#1817`](https://github.com/jesdga95/basalt/issues/1817) (slot-0 long-prompt admission preemption — *resolved*), [`#1799`](https://github.com/jesdga95/basalt/issues/1799) (`qwen4exp` token suppression / `slot_bias` — *resolved*), [`#1389`](https://github.com/jesdga95/basalt/issues/1389) & [`#1388`](https://github.com/jesdga95/basalt/issues/1388) (batch decode window scheduling & wide-chunk resume — *resolved*).

### Open-Source Projects & Releases
- **[`caprun`](https://github.com/jamessmhong-droid/caprun):** Zero-dependency (`stdlib`) AI Agent Control Tower, OOM Seatbelt, Data/API Exfiltration Shield, Loop/Cost Guard & Container Isolator for macOS, Windows, and Linux.
- **[`basalt-deepseek-kit`](https://github.com/jamessmhong-droid/basalt-deepseek-kit):** 0-ULP Engram widener, official `F32`/`BF16` tensor splicer, `DSpark` `Q8_0` drafter converter, and deterministic `temperature=0` AIME + algorithms evaluation suite.
- **[`golf-shot-tracer`](https://github.com/jamessmhong-droid/golf-shot-tracer):** Daytime-robust 3D aerodynamic golf shot tracer engine and cross-agent AI skill (`Claude Code`, `Antigravity`, `Cursor`).
- **Hugging Face Models ([`huggingface.co/jamessmhong`](https://huggingface.co/jamessmhong) — 500K+ downloads):** [`DeepSeek-V4.1-Flash-1214-OpenUncensored-Basalt`](https://huggingface.co/jamessmhong/DeepSeek-V4.1-Flash-1214-OpenUncensored-Basalt) & [`DeepSeek-V4.1-Flash-1214-Basalt`](https://huggingface.co/jamessmhong/DeepSeek-V4.1-Flash-1214-Basalt) (verified single-file `.basalt` packs for 256 GB RAM workstations).
