<p align="center">
<h1 align="center">
  <img src="https://leon-gittech.github.io/Verl_GUI/icon.png" alt="BEPA" height="40"> BEPA
  <br>
  <span style="font-size:22px;">From Off-Policy to On-Policy: Enhancing GUI Agents via Bi-level Expert-to-Policy Assimilation</span>
</h1>
</p>

<p align="center">
  <b>Zezhou Wang<sup>1</sup></b>, <b>Ziyun Zhang<sup>2</sup></b>, <b>Xiaoyi Zhang<sup>3</sup></b>, <b>Zhuzhong Qian<sup>1</sup></b>, <b>Yan Lu<sup>3</sup></b>
  <br>
  <sup>1</sup>Nanjing University, <sup>2</sup>Peking University, <sup>3</sup>Microsoft Research Asia
</p>

<p align="center">
  <a href="https://aclanthology.org/2026.acl-long.1082/"><img src="https://img.shields.io/badge/ACL%202026-Paper-b31b1b.svg" alt="ACL 2026"></a>
  <a href="https://arxiv.org/abs/2601.05787"><img src="https://img.shields.io/badge/arXiv-2601.05787-b31b1b.svg" alt="arXiv"></a>
  <a href="https://leon-gittech.github.io/Verl_GUI/"><img src="https://img.shields.io/badge/Project-Website-blue.svg" alt="Website"></a>
  <a href="https://huggingface.co/LEONW24/BEPA-7B-S2"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-BEPA--7B--S2-yellow.svg" alt="Model"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a>
</p>

<p align="center">
&nbsp;&nbsp;🌐 <a href="https://leon-gittech.github.io/Verl_GUI/">Website</a>&nbsp;&nbsp; | &nbsp;&nbsp;🏛️ <a href="https://aclanthology.org/2026.acl-long.1082/">ACL Anthology</a>&nbsp;&nbsp; | &nbsp;&nbsp;📑 <a href="https://arxiv.org/abs/2601.05787">arXiv</a>&nbsp;&nbsp; | &nbsp;&nbsp;🤖 <a href="https://huggingface.co/LEONW24/BEPA-7B-S2">Model</a>&nbsp;&nbsp; | &nbsp;&nbsp;🤗 <a href="">Dataset (coming soon)</a>&nbsp;&nbsp;
</p>

<p align="center">
  🏆 <b>#1 Open-Source End-to-End Model on OSWorld (15 steps)</b>: Achieves <b>32.13%</b> success rate, surpassing all open-source end-to-end models.<br>
  📊 <b>Extreme Data Efficiency</b>: Matches GUI-OWL-7B performance using only <b>128 training tasks</b>.
</p>

<p align="center">
  <img src="https://leon-gittech.github.io/Verl_GUI/stats/overview.png" alt="BEPA Overview" width="90%">
</p>

## 📢 Updates
- **2026-07**: We release the full **BEPA** & **Verl-GUI** open-source codebase, data preparation pipeline, and launch recipes for BEPA, ablations, and baselines (accepted at **ACL 2026**, [ACL Anthology](https://aclanthology.org/2026.acl-long.1082/)).
- **2026-06**: We release [Skill2Poster](https://github.com/LEON-gittech/Skill2Poster), a Codex skill pack used to turn this paper into an accurate A0 HTML/PDF academic poster workflow. The example poster and BibTeX are available at the [Skill2Poster project page](https://leon-gittech.github.io/Skill2Poster/).
- **2026-01**: We release the webpage and model [BEPA-7B-S2](https://huggingface.co/LEONW24/BEPA-7B-S2). Check it out!

## 📖 TL;DR

We propose **BEPA** (Bi-Level Expert-to-Policy Assimilation), a framework that turns static expert traces into dynamic, policy-aligned guidance for GUI agents. BEPA improves UITARS1.5-7B from **22.87%** to **32.13%** on OSWorld-Verified (+9.26 points).

## 🔍 Introduction

Vision-language models are increasingly deployed as **computer-use agents (CUAs)** that operate desktops and browsers. Top-performing CUAs are framework-based systems that decompose planning and execution, while end-to-end screenshot-to-action policies are easier to deploy but lag behind on benchmarks such as OSWorld-Verified.

We ask: *How can reinforcement learning from verifiable rewards (RLVR) best exploit a small pool of expert trajectories to train end-to-end policies?*

Naively mixing these off-policy traces into on-policy RLVR is brittle due to:
- **Structural Mismatch:** Framework traces interleave multiple roles (planning, execution, grounding) that end-to-end policies cannot directly imitate.
- **Distribution Gap:** Even after format conversion, trajectories remain far from the base-policy manifold.

<p align="center">
  <img src="https://leon-gittech.github.io/Verl_GUI/stats/distribution_bias.png" alt="Distribution Bias" width="90%">
</p>

## 🚀 BEPA: Bi-Level Expert-to-Policy Assimilation

BEPA operates in two complementary stages:

### LEVEL-1: Self-Rolled Execution
Transforms alien expert traces into policy-compatible trajectories. We abstract the expert trajectory into a compact natural-language plan, then let the base policy act in the environment with plan conditioning. This produces trajectories that lie much closer to the policy's manifold.

### LEVEL-2: Self-Aligned Assimilation
Dynamically maintains a per-task cache, injecting guided trajectories into GRPO updates only upon *total on-policy failure*. The cache is continuously refreshed with the policy's own successful executions, ensuring the off-policy signal evolves alongside the agent.

## 📊 Main Results

BEPA achieves **32.13%** success on OSWorld-Verified, improving over UITARS1.5-7B (22.87%) by **+9.26 points (+40.5% relative)** and over GRPO (23.60%) by **+8.53 points (+36.1% relative)**.

| Method | D<sub>expert_only</sub> | D<sub>train</sub> | D<sub>held_out</sub> | Overall (%) |
|--------|-------------------------|-------------------|----------------------|-------------|
| UITARS1.5-7B | 18.52 | 55.12 | 5.74 | 22.87 |
| GRPO | 11.11 | 58.02 | 5.32 | 23.60 |
| Trace Replacement | 18.52 | 66.50 | 1.29 | 23.91 |
| LUFFY | 19.01 | 65.44 | 2.16 | 24.11 |
| LEVEL-1 | 25.93 | 69.20 | 5.05 | 27.30 |
| LEVEL-2 | 29.18 | 71.65 | 7.48 | 29.74 |
| **BEPA (ours)** | **35.19** | **73.23** | **10.30** | **32.13** |

## 🛠️ Verl-GUI: Training Framework

As part of this work, we release **Verl-GUI**, a highly scalable distributed training framework for long-horizon, multi-turn vision-language GUI agent training built upon veRL.

> [!NOTE]
> **Microsoft Compute Cluster Optimization & General Decoupled Architecture:** Our cluster orchestration and cross-cluster I/O pipeline were originally engineered and heavily optimized for **Microsoft's heterogeneous compute clusters**, where high-bandwidth GPU training clusters (IB/NVLink) and large-scale rollout clusters (PCIe GPU + CPU KVM nodes) are physically isolated across networks without a shared POSIX filesystem—leveraging **AzCopy + Azure Blob Storage** (`azcopy_wrapper`) for high-throughput parallel transfer of model checkpoints and rollout trajectories.
>
> At the same time, **the decoupled training–rollout (`训推分离`) architecture itself is completely general and storage-agnostic**. Through a unified storage abstraction layer (`verl/communication/`), you can switch `storage.backend` with a single flag between **local/shared filesystems (NFS, NAS, Lustre)** (enabled by default in all `examples/` recipes) and **Azure Blob Storage**, or extend it to other object stores (e.g., S3, GCS, OSS) without touching trainer or rollout logic.

<p align="center">
  <img src="https://leon-gittech.github.io/Verl_GUI/stats/verl_gui_architecture.png" alt="Verl-GUI Architecture" width="90%">
</p>

### ✨ System & Algorithmic Highlights

1. **Eliminating Multi-Turn OOM & Training–Inference Context Mismatch via Stepwise RL (`use_stepwise_logprob` & `step_grpo`):**
   - **Key Finding (Compute Bottleneck $\rightarrow$ Algorithmic Mismatch):** Naive trajectory-concatenated RL packs an entire multi-turn episode into a single sequence containing **all historical high-resolution screenshots** ($1 \dots T$), which both **immediately triggers OOM on 40 GB GPUs** and introduces a critical **training–inference distribution mismatch**—since VLM GUI agents during inference retain full text history but feed **only a sliding window of the most recent screenshots** (e.g., the last 1–3 images via `max_history_images`, $\log \pi_\theta(a_t \mid o_{\le t})$ vs. $\log \pi_{\text{rollout}}(a_t \mid o_{t-K+1:t}, h_{<t})$).
   - **Stepwise RL Reformulation (Dual Compute & Algorithm Gain):** Verl-GUI reformulates multi-turn GUI RL into **stepwise RL training** (`stepwise_flatten` + `adv_estimator=step_grpo` + `use_stepwise_logprob=true`). `RolloutService` records the *exact* sliding-window multimodal context (`obs_messages`) seen by vLLM at every step $t$, simultaneously **eliminating long-sequence OOM** and ensuring **bit-exact context alignment** between rollout sampling and FSDP policy updates.

2. **98.8% Bandwidth Compression & Distributed Worker-Local Tensor Reconstruction (`use_obs_messages_reconstruction`):**
   - Transmitting pre-expanded VLM `pixel_values` tensors across a 15-step × 128-env rollout batch consumes **~67 GB per batch**, choking both cross-cluster network links and intra-cluster Ray object-store RPCs.
   - Verl-GUI instead transmits lightweight compressed images + text dialogue history (**~0.8 GB per batch — 98.8% reduction**) across clusters and dispatches shards directly to **each FSDP GPU worker node**, where every GPU node reconstructs its own visual tensors (`pixel_values` & `image_grid_thw`) locally in parallel right before forward/backward passes—eliminating both network and head-node bottlenecks.

3. **Async Dual-Pipeline Rollout Engine (`enable_async_step_records`):**
   - Splits the rollout critical path into two concurrent pipelines: the main thread executes lightweight prompt formatting (~10 ms) → vLLM inference → OSWorld VM execution, while a background pool (`AsyncStepRecordProcessor`) performs full Qwen2-VL tokenization (~200 ms) and zero-copy PIL message caching—reducing per-step rollout latency by **~25% (850 ms → 620 ms)**.

4. **Heterogeneous Cluster Disaggregation & Pluggable Cross-Cluster I/O (`verl/communication/`):**
   - **Why Disaggregate Trainer & Rollout:** In real-world clusters, high-memory GPUs often lack fast interconnect while fast-interconnect GPUs have tighter memory—for instance, in our cluster **80GB A100s were PCIe-only** (ideal for large-KV-cache vLLM serving, bottlenecked for FSDP collective communication) whereas **NVLink A100s only had 40GB VRAM** (fast FSDP synchronization, too tight to co-locate vLLM + training). Decoupling **Rollout onto 8 × PCIe A100 80GB** (+ CPU KVM/Docker nodes) and **Trainer onto 16 × NVLink A100 40GB** lets each hardware pool play to its exact physical strength.
   - Supports high-concurrency **AzCopy / Azure Blob Storage** transfer (`azcopy_wrapper` + atomic `.UPLOADING` markers) tailored for isolated cloud clusters, alongside zero-config **shared/local filesystem** (`filesystem`) storage.

5. **Node-Level Distributed Checkpoint Broadcasting & Zero-FSDP Rollout Serving:**
   - Trainer merges FSDP shards into HuggingFace safetensors checkpoints; Ray resource-pinned `CheckpointDownloader` actors (`checkpoint_downloader: 1` per rollout GPU node) pull weights once per node in parallel (`ParallelIOManager` overlaps checkpoint download with trajectory upload), serving pure `vLLM` / `SGLang` rollout actors with zero FSDP memory overhead.

6. **Unified Sync & Async Modes, Valid-Group Accumulation & K-Round KVM Scaling:**
   - **Both Sync (On-Policy) & Async Modes Supported (`enable_async_queue`):** Verl-GUI natively supports both synchronous on-policy training and fully asynchronous producer–consumer queueing. Empirically, we observed that asynchronous rollout on long-horizon GUI tasks introduces non-trivial off-policy lag requiring dedicated algorithmic correction; our main BEPA experiments therefore converged on **synchronous on-policy execution (`enable_async_queue=false`)**, while **preserving the full asynchronous pipeline** to support future research on async/off-policy agentic RL.
   - **Valid-Group Accumulation & K-Round Slicing (`enable_batch_accumulation`, `KRoundProcessor`):** Filters zero-variance rollout groups across rounds until accumulating a full batch of informative/assimilated task groups, slices oversized batches into $K$ waves to fit arbitrary VM concurrency, and runs `docker_cleaner` actors for automatic orphan VM recovery.

---

## 📁 Repository Structure

```text
Verl_GUI/
├── verl/                         # Core Verl-GUI distributed RL/SFT training & rollout engine
│   ├── communication/            # Pluggable storage layer (filesystem & AzCopy/Azure Blob)
│   ├── infrastructure/           # Docker / KVM environment lifecycle management
│   ├── task_manager/             # TrainerTaskManager, RolloutOrchestrator, services
│   ├── trainer/                  # AsyncRayPPOTrainer, Step-GRPO, ExpertHashMap
│   └── workers/                  # FSDP actor workers, vLLM/SGLang rollout, EnvWorker
├── OSWorld/                      # OSWorld benchmark & multi-env execution harness
├── azcopy_wrapper/               # High-concurrency AzCopy wrapper for Azure Blob Storage
├── scripts/                      # Cluster entry points, BEPA data pipeline, KVM/Ray helpers
│   ├── trainer_cluster_entry.py  # Trainer Ray cluster entrypoint
│   ├── rollout_cluster_entry.py  # Rollout Ray cluster & standalone eval entrypoint
│   ├── extract_expert_plans.py   # BEPA LEVEL-1: extract step-by-step plans from expert traces
│   ├── convert_expert_traces.py  # Offline baseline: convert framework traces to UI-TARS format
│   ├── build_dataset_from_traces.py
│   ├── host_vllm.sh
│   ├── setup_kvm.sh
│   └── start_ray_usermode.sh
├── examples/                     # Ready-to-run launch recipes for BEPA, ablations & baselines
│   ├── common_env.sh             # Shared env vars, logger, and storage backend helpers
│   ├── bepa/                     # Full BEPA (LEVEL-1 + LEVEL-2)
│   ├── ablation/                 # LEVEL-1 Only and LEVEL-2 Only ablations
│   ├── baselines/                # GRPO, Trace Replacement, LUFFY, SFT, RL+SFT
│   └── eval/                     # Standalone evaluation & LEVEL-1 self-roll collection
└── data/
    └── task_splits/              # Expert task ID splits for tracked metrics
        ├── self_rolled_new_task.txt
        ├── exclusive_s2.txt
        ├── exclusive_owl.txt
        └── exclusive_s2_plus_owl.txt
```

---

## ⚙️ Installation & Environment Setup

### 1. Python Environment & Packages

We recommend **Python 3.10** with CUDA-enabled PyTorch:

```bash
conda create -n verl_gui python=3.10 -y
conda activate verl_gui

pip install -r requirements.txt
pip install -e .

# Install OSWorld desktop environment package
cd OSWorld && pip install -e . && cd ..
```

### 2. Docker & KVM Setup (Rollout Environment Nodes)

OSWorld executes Ubuntu desktop VMs inside Docker containers accelerated by KVM. Run the following on each rollout CPU/Docker worker node:

```bash
# Enable /dev/kvm permissions for the current user
bash scripts/setup_kvm.sh

# Pre-create per-worker OSWorld cache directories (8 workers per node by default)
mkdir -p cache_dirs/cache_{0..7}
```

> [!TIP]
> After starting your Ray cluster, verify that every Docker worker actor can access `/dev/kvm` using:
> ```bash
> bash scripts/verify_ray_kvm.sh
> ```
> To sync `OSWorld` onto remote Ray worker nodes, run `python scripts/install_osworld_on_workers.py`.

---

## 🧩 LEVEL-1 Data Preparation Pipeline

BEPA converts raw expert demonstrations (e.g., Agent S2 or GUI-Owl-7B) into policy-manifold trajectories via three steps:

### Step 1: Extract High-Level Step-by-Step Plans

Abstract raw expert trajectories into compact natural-language step-by-step plans $p_x = \phi(\tau_x^{E})$ (saved as `<PLAN_DIR>/<domain>/<task_id>.txt`):

```bash
python scripts/extract_expert_plans.py \
    --input_dir ./raw_expert_traces \
    --output_dir ./plans
```

### Step 2: Plan-Conditioned Self-Rolling (or Trace Conversion for Baselines)

**For BEPA (LEVEL-1):** Launch local vLLM inference workers and run `OSWorld/run_multienv_uitars15_v1.py` with plan-conditioned retry enabled (`--enable_retry --plan_dir ./plans`):

```bash
PLAN_DIR=./plans \
RESULT_DIR=./results_level1_self_roll \
bash examples/eval/collect_level1_self_roll.sh ByteDance-Seed/UI-TARS-1.5-7B
```

*(Optional, for offline baselines)* Convert raw framework traces into UI-TARS-compatible instruction–response pairs $\mathcal{D}_{\text{conv}}$:

```bash
python scripts/convert_expert_traces.py \
    --input_dir ./raw_expert_traces \
    --output_dir ./converted_traces
```

### Step 3: Build Tokenized Step-GRPO / SFT Cache

Tokenize successful trajectories into `<output_dir>/<domain>/<task_id>_step_*.pt` files using `scripts/build_dataset_from_traces.py`.

- **For BEPA / LEVEL-1 (self-rolled with plan injection):** pass `--dataset_mode step_grpo --save_obs_messages --plan_injection` so the injected plan prefix is stripped from step 0 to match on-policy conditioning (`TraceLoader` natively reads OSWorld `<domain>/<task_id>/traj.jsonl` + `result.txt > 0`):

```bash
python scripts/build_dataset_from_traces.py \
    --jsonl_root ./results_level1_self_roll/pyautogui/screenshot/ui-tars \
    --screenshot_root ./results_level1_self_roll/pyautogui/screenshot/ui-tars \
    --output_dir ./datasets/bepa_level1_self_rolled \
    --model_name_or_path ByteDance-Seed/UI-TARS-1.5-7B \
    --dataset_mode step_grpo \
    --save_obs_messages \
    --plan_injection
```

- **For LEVEL-2 Only / Trace Replacement / LUFFY (converted offline traces):**

```bash
python scripts/build_dataset_from_traces.py \
    --jsonl_root ./converted_traces \
    --screenshot_root ./raw_expert_traces \
    --output_dir ./datasets/converted_expert \
    --model_name_or_path ByteDance-Seed/UI-TARS-1.5-7B \
    --dataset_mode step_grpo \
    --save_obs_messages
```

- **For SFT / RL+SFT baselines (pre-computed pixel inputs):**

```bash
python scripts/build_dataset_from_traces.py \
    --jsonl_root ./converted_traces \
    --screenshot_root ./raw_expert_traces \
    --output_dir ./datasets/converted_expert_sft \
    --model_name_or_path ByteDance-Seed/UI-TARS-1.5-7B \
    --dataset_mode sft
```

---

## 🚂 Distributed Cluster Setup & Training (`Verl-GUI`)

### 1. Start Independent Trainer & Rollout Ray Clusters

Verl-GUI decouples **Trainer** and **Rollout** into two separate Ray clusters:

- **Trainer Ray Cluster** (high-bandwidth GPU nodes for FSDP training):

```bash
# Head node
ray start --head --port=6379 --num-gpus=8 --resources='{"fsdp_cleaner": 1}'
# Worker node(s)
ray start --address=<TRAINER_HEAD_IP>:6379 --num-gpus=8 --resources='{"fsdp_cleaner": 1}'
```

- **Rollout Ray Cluster** (GPU inference nodes + CPU/Docker environment nodes):

```bash
# Rollout head / GPU inference node(s) (requires checkpoint_downloader resource)
ray start --head --port=2468 --num-gpus=4 --resources='{"checkpoint_downloader": 1}'
# Additional GPU rollout nodes
ray start --address=<ROLLOUT_HEAD_IP>:2468 --num-gpus=4 --resources='{"checkpoint_downloader": 1}'

# CPU/Docker environment nodes (via helper script; sets docker:<IP> and docker_cleaner)
bash scripts/start_ray_usermode.sh worker <ROLLOUT_HEAD_IP> 2468 8 1
```

### 2. Storage Backend & Sync vs. Async Queue

All scripts in `examples/` source [`examples/common_env.sh`](examples/common_env.sh) and use **local/shared filesystem storage by default** (zero external credentials required):

```bash
# Default: Shared / Local Filesystem (e.g., NFS / NAS mounted across trainer & rollout)
export STORAGE_BACKEND=filesystem
export STORAGE_PATH=/path/to/shared_storage
```

To use **Azure Blob Storage** instead, export your Azure environment variables:

```bash
export STORAGE_BACKEND=azure
export AZURE_STORAGE_ACCOUNT=<your_storage_account>
export AZURE_CONTAINER=<your_container>
export AZURE_SAS_TOKEN=<your_sas_token>
export AZURE_TEMP_DIR=/tmp/azure_checkpoints
```

- **Sync (On-Policy) vs. Async Task Queue:** Synchronous on-policy execution is enabled by default (`ENABLE_ASYNC_QUEUE=false`), which our BEPA experiments converged on after observing non-trivial off-policy drift under fully asynchronous GUI rollouts. The complete asynchronous task-queue pipeline remains preserved—set `ENABLE_ASYNC_QUEUE=true` on both `trainer.sh` and `rollout.sh` to experiment with async/off-policy RL algorithms.
- **Logging:** By default `LOGGER=[console,wandb]`. Export `WANDB_API_KEY` for Weights & Biases logging, or set `LOGGER=[console]` for console-only logging.

### 3. Training Recipes (`BEPA`, Ablations, Baselines)

Launch `trainer.sh` on the Trainer Ray cluster head and `rollout.sh` on the Rollout Ray cluster head with matching `EXPERIMENT_PREFIX`, `ROLLOUT_N`, `AGENT_TYPE`, `ENABLE_ASYNC_QUEUE`, and storage settings:

| Method | Trainer Script | Rollout Script | Key Flags / Notes |
|--------|---------------|----------------|-------------------|
| **BEPA (Ours)** | [`examples/bepa/trainer.sh`](examples/bepa/trainer.sh) | [`examples/bepa/rollout.sh`](examples/bepa/rollout.sh) | LEVEL-1 self-rolled cache + `enable_dynamic_hashmap=true` + `luffy_only_all_fail=true` + `UPDATE_STRATEGY=random` |
| **LEVEL-1 Only** | [`examples/ablation/level1_only/trainer.sh`](examples/ablation/level1_only/trainer.sh) | [`examples/ablation/level1_only/rollout.sh`](examples/ablation/level1_only/rollout.sh) | Self-rolled cache with `enable_dynamic_hashmap=false` |
| **LEVEL-2 Only** | [`examples/ablation/level2_only/trainer.sh`](examples/ablation/level2_only/trainer.sh) | [`examples/ablation/level2_only/rollout.sh`](examples/ablation/level2_only/rollout.sh) | Converted expert seed (`./datasets/converted_expert`) + `enable_dynamic_hashmap=true` |
| **GRPO** | [`examples/baselines/grpo/trainer.sh`](examples/baselines/grpo/trainer.sh) | [`examples/baselines/grpo/rollout.sh`](examples/baselines/grpo/rollout.sh) | Pure on-policy Step-GRPO (`enable_trace_replacement=false`) |
| **Trace Replacement** | [`examples/baselines/trace_replacement/trainer.sh`](examples/baselines/trace_replacement/trainer.sh) | [`examples/baselines/trace_replacement/rollout.sh`](examples/baselines/trace_replacement/rollout.sh) | `enable_trace_replacement=true`, `luffy_mode=false` |
| **LUFFY** | [`examples/baselines/luffy/trainer.sh`](examples/baselines/luffy/trainer.sh) | [`examples/baselines/luffy/rollout.sh`](examples/baselines/luffy/rollout.sh) | `luffy_mode=true`, `luffy_only_all_fail=false`, `luffy_gamma=0.1` |
| **SFT** | [`examples/baselines/sft/trainer.sh`](examples/baselines/sft/trainer.sh) | *(N/A)* | `algorithm.sft_only_mode=true`, 3 epochs, batch size 16 |
| **RL + SFT** | [`examples/baselines/rl_plus_sft/trainer.sh`](examples/baselines/rl_plus_sft/trainer.sh) | [`examples/baselines/rl_plus_sft/rollout.sh`](examples/baselines/rl_plus_sft/rollout.sh) | `enable_sft_loss=true`, `sft_loss_coef=1.0`, `ppo_loss_coef=1.0` |

Example — running full **BEPA** on a shared filesystem:

```bash
# On Trainer Cluster Head
STORAGE_PATH=/mnt/shared/verl_gui bash examples/bepa/trainer.sh

# On Rollout Cluster Head
STORAGE_PATH=/mnt/shared/verl_gui bash examples/bepa/rollout.sh
```

> [!NOTE]
> Supported dynamic cache update strategies (`UPDATE_STRATEGY`): `random` (paper default), `shortest_step`, `highest_oldlogprob`, and `lowest_entropy`.

### 4. Extensibility: Alternative Backbones & Hybrid Experts

- **OpenCUA-7B Backbone:** Switch `MODEL_PATH` and `AGENT_TYPE=opencua` on both trainer and rollout:

```bash
MODEL_PATH=xlangai/OpenCUA-7B AGENT_TYPE=opencua bash examples/bepa/trainer.sh
MODEL_PATH=xlangai/OpenCUA-7B AGENT_TYPE=opencua bash examples/bepa/rollout.sh
```

- **Hybrid Experts (Agent S2 + GUI-Owl):** Merge the Agent S2 and GUI-Owl LEVEL-1 caches (preferring Agent S2 where both succeed) and point `EXPERT_TASK_IDS_FILE` to [`data/task_splits/exclusive_s2_plus_owl.txt`](data/task_splits/exclusive_s2_plus_owl.txt):

```bash
EXPERT_DATASET_PATH=./datasets/bepa_s2_plus_owl \
EXPERT_TASK_IDS_FILE=data/task_splits/exclusive_s2_plus_owl.txt \
bash examples/bepa/trainer.sh
```

---

## 🧪 Evaluation

### 1. Standalone Rollout Cluster Evaluation

Evaluate any HuggingFace model or merged checkpoint (`python scripts/model_merger.py --local_dir <fsdp_ckpt_dir>`) directly on the Rollout Ray cluster:

```bash
# UI-TARS / BEPA-7B-S2 evaluation
bash examples/eval/eval_uitars.sh LEONW24/BEPA-7B-S2

# OpenCUA evaluation
bash examples/eval/eval_opencua.sh /path/to/opencua_checkpoint
```

### 2. vLLM + OSWorld Evaluation

You can also serve a checkpoint with `scripts/host_vllm.sh` and run OSWorld's multi-environment evaluator directly:

```bash
bash scripts/host_vllm.sh LEONW24/BEPA-7B-S2 &
cd OSWorld
python run_multienv_uitars15_v1.py \
    --headless \
    --provider_name docker \
    --model ui-tars \
    --server_ip http://127.0.0.1 \
    --server_port 9000 \
    --vllm_workers 4 \
    --num_envs 16 \
    --max_steps 15 \
    --test_all_meta_path evaluation_examples/test_all.json \
    --result_dir ./eval_results
```

---

## 📝 Citation

If you find BEPA or Verl-GUI useful in your research, please cite our ACL 2026 paper:

```bibtex
@inproceedings{wang-etal-2026-policy,
    title = "From Off-Policy to On-Policy: Enhancing {GUI} Agents via Bi-level Expert-to-Policy Assimilation",
    author = "Wang, Zezhou  and
      Zhang, Ziyun  and
      Zhang, Xiaoyi  and
      Qian, Zhuzhong  and
      Lu, Yan",
    booktitle = "Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
    year = "2026",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.acl-long.1082/",
    doi = "10.18653/v1/2026.acl-long.1082",
}
```

## 📄 License

This project is released under the [MIT License](LICENSE).

## 🙏 Acknowledgements

We thank the following open-source projects for making this work possible:

- [verl](https://github.com/volcengine/verl) for the distributed RL training framework.
- [EasyR1](https://github.com/hiyouga/EasyR1) for multimodal RL training abstractions.
- [ARPO](https://github.com/RUC-NLPIR/ARPO) for agentic RL inspirations.
- [vLLM](https://github.com/vllm-project/vllm) and [SGLang](https://github.com/sgl-project/sglang) for fast inference serving.
- [OSWorld](https://github.com/xlang-ai/OSWorld) for the execution-based GUI agent benchmark.
