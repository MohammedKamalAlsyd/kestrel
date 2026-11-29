# Kestrel

**Kestrel** is an open pretraining project built to see how far a modern sub-1B decoder-only language model can be pushed against OpenAI's 1.5B **GPT-2 XL** on classic language modeling (**WikiText-103**, **LAMBADA**) and zero-shot reasoning benchmarks (**HellaSwag**, **PIQA**, **WinoGrande**, **ARC-Easy**, **ARC-Challenge**).

Rather than guessing an architecture upfront, we ran a controlled 3-track pretraining bake-off on `Nemotron-ClimbMix (400B)` under the exact same tokenizer, data pipeline, Muon + AdamW optimizer, and 500-step (`65.5M`-token) budget on Kaggle 2x Tesla T4 GPUs. Every run is logged on [DagsHub MLflow](https://dagshub.com/mohammedkamalalsyd/kestrel.mlflow) and every checkpoint is published on Hugging Face Hub.

**Selected Architecture:** [`Kestrel-700M-MoE-16`](https://huggingface.co/MohammedKamal23/kestrel-700m-moe16) (`684.1M` total parameters, `221.7M` active per token).

---

## Selected Architecture: `Kestrel-700M-MoE-16`

`Kestrel-700M-MoE-16` ([`configs/model/kestrel_700m_moe16.json`](configs/model/kestrel_700m_moe16.json)) is a 24-layer fine-grained Mixture-of-Experts Transformer designed to keep per-token compute and KV cache tight while holding nearly 2x the total parameter capacity of a 350M dense model:

- **Backbone:** `24` layers, `hidden_size = 896`, tied GPT-2 padded vocabulary (`50,304`, Tensor Core multiple of 64), `2,048` context window.
- **Attention & KV Cache:** 7:1 Grouped-Query Attention (`14` query heads, `2` KV heads, `head_dim = 64`), QK-Norm, Peri-RMSNorm, 3:1 **RNoPE-SWA** (`512`-token sliding window with RoPE on local layers, global NoPE every 4th layer), and **ResFormer** value residuals (`V0 -> Vl`). KV cache is **`12.0 KB/token`** in FP16/BF16, nearly half that of the 350M dense baseline (`22.5 KB/token`).
- **Sparse FFN (MoE):** `1` always-on shared SwiGLU expert (`d_shared = 1024`) plus `16` routed SwiGLU experts (`top-2`, `d_exp = 512`) with sigmoid routing and **Auxiliary-Loss-Free Load Balancing (ALF-LB)** (`update_moe_biases()` synced across DDP ranks). During training it held a normalized routing entropy of **`0.993 / 1.0`**, keeping all 16 experts evenly loaded without router collapse.
- **Optimization:** Native PyTorch **Muon** on 2D hidden matrices + **AdamW** on embeddings, norms, and biases, WSD learning-rate schedule, output z-loss (`1e-4`), and chunked LM-head cross-entropy (`512` tokens).

![Kestrel-700M-MoE-16 Architecture](docs/images/arch_3_kestrel_700m_moe16.png)

---

## 3-Architecture Bake-Off Results (`65.5M` Tokens on 2x T4)

All three candidates trained through the same loop ([`src/kestrel/train.py`](src/kestrel/train.py)) at `131,072` tokens/step for 500 steps (`65,536,000` tokens) in FP16 with `GradScaler` and gradient checkpointing. Full comparison notebooks and charts live in [`notebooks/train-kestral.ipynb`](notebooks/train-kestral.ipynb).

| Rank | Blueprint | Total / Active Params | KV Cache | Best Val Loss | Final Val PPL | Common / Tail Loss | Long-Ctx Gain | eRank / `d` | `alpha` (500) | Mean Tok/s | GPU-Hours | Score | Checkpoint |
| :---: | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| **#1** | **Kestrel-700M-MoE-16** | **684.1M / 221.7M** | **12.0 KB/tok** | 3.8791 | 48.38 | **2.378** / 5.695 | +0.345 | **60.54%** | **0.772** | **3,904** | **9.41** | **95.8** | [HF Hub](https://huggingface.co/MohammedKamal23/kestrel-700m-moe16) |
| **#2** | Kestrel-350M-Dense | 347.0M / 347.0M | 22.5 KB/tok | **3.8602** | **47.47** | 2.384 / **5.649** | **+0.348** | 58.55% | 0.766 | 2,023 | 17.90 | 64.6 | [HF Hub](https://huggingface.co/MohammedKamal23/kestrel-350m-dense) |
| **#3** | Kestrel-350M-Hybrid-GDN-H1 | 409.9M / 409.9M | **5.25 KB/tok** | 4.2023 | 66.84 | 2.464 / 6.320 | +0.254 | 57.62% | 0.358 | 2,699 | 13.42 | 12.2 | [HF Hub](https://huggingface.co/MohammedKamal23/kestrel-350m-hybrid-gdn) |

### Why `Kestrel-700M-MoE-16` Won

1. **Virtually tied with Dense on quality, at almost half the compute:** At 65.5M tokens, `Dense` (`3.8602`) and `MoE-16` (`3.8791`) are within `0.019` nats of each other, and `MoE-16` actually edged `Dense` on common tokens (`2.378` vs `2.384`) while matching its long-context gain (`+0.345` vs `+0.348` nats). Meanwhile, `MoE-16` reached that point in **`9.41` GPU-hours** vs **`17.90` GPU-hours** for `Dense`.
2. **Best hidden-space utilization and scaling slope:** Because `MoE-16` has `d_model = 896` instead of `960`, normalizing effective rank by hidden width puts it ahead at every checkpoint (**`60.54%`** vs `58.55%` for `Dense` and `57.62%` for `Hybrid-GDN`), paired with the highest power-law scaling slope (`alpha = 0.772`).
3. **Why `Hybrid-GDN` fell to #3:** Stratified losses show the exact bottleneck. On frequent tokens (`<1k` rank), `Hybrid-GDN` stays close (`2.464` vs `2.378`), but on rare/tail tokens it falls to `6.320` compared to `5.649–5.695` for the attention models, and its long-context gain (`+0.254`) lags behind. Its `5.25 KB/tok` KV footprint is attractive for long contexts, though at this token budget pure/sparse attention is substantially stronger.

> **Honest caveats:**
> - `Kestrel-350M-Dense` trained before we patched GQA to expand KV heads explicitly for PyTorch's fused Memory-Efficient SDPA kernel, so on identical code the raw throughput gap between `Dense` and `MoE-16` is smaller than 1.9x (though `MoE-16` still executes 36% fewer active parameters per token).
> - `Kestrel-700M-MoE-16` stores `684.1M` total weights, roughly 2x the disk and weight VRAM of `Kestrel-350M-Dense` (`347.0M`). If weight memory is strictly capped, `Dense` is the runner-up.

### Bake-Off Plots (Pulled From DagsHub)

![Kestrel Core Curves](docs/images/bakeoff_core_curves.png)

![Kestrel Deep Diagnostics](docs/images/bakeoff_deep_diagnostics.png)

![Kestrel Multi-Criteria Ranking](docs/images/bakeoff_ranking.png)

---

## Pretraining Dataset: `Nemotron-ClimbMix (400B)`

Kestrel trains on **one corpus from start to finish**—[`karpathy/climbmix-400b-shuffle`](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle) (shuffled `nvidia/Nemotron-ClimbMix`)—chosen without peeking at held-out eval sets by pairing our local corpus audit ([`notebooks/01_dataset_audit.ipynb`](notebooks/01_dataset_audit.ipynb), [`docs/dataset_justification.md`](docs/dataset_justification.md)) with NVIDIA's CLIMB scaling study ([arXiv:2504.13161](https://arxiv.org/pdf/2504.13161)):

- **Controlled scaling:** On 1B models trained across 32B–400B tokens, `ClimbMix` reaches `52.43%` average across 12 downstream benchmarks (ahead of `DCLM-Baseline` at `~50.2%` and `FineWeb-Edu` at `~49.4%`).
- **Audit breakdown:** In our `all-MiniLM-L6-v2` topic clustering (`K = 12` over `3.5M` GPT-2 tokens/corpus), `60.6%` of `ClimbMix` documents fall into science/health/climate (`38.2%`) and Q&A/how-to explanations (`22.4%`), compared to `7.6%` core science in `OpenWebText`.
- **Trade-offs noted upfront:** Upstream `Nemotron-ClimbMix` uses `CC-BY-NC-4.0` (non-commercial research). Our commercially permissive backup from the audit is `DCLM-Baseline 1.0` (`CC-BY-4.0`).

---

## Repository Layout

- [`configs/model/`](configs/model/) — Production configs for all 3 tracks (`kestrel_700m_moe16.json`, `kestrel_350m_dense.json`, `kestrel_350m_hybrid_gdn.json`).
- [`configs/train/climbmix_pretrain.json`](configs/train/climbmix_pretrain.json) — Shared pretraining recipe (Muon + AdamW, WSD schedule, packed streaming).
- [`src/kestrel/models/`](src/kestrel/models/) — Modular HF-compatible `KestrelConfig` / `KestrelForCausalLM` (`gqa`, `gated_deltanet`, `moe`, `swiglu`, `rmsnorm`, `rope`, `kv_cache`).
- [`src/kestrel/train.py`](src/kestrel/train.py) — Unified single-GPU / `torchrun` DDP training loop with auto-resume, checkpoint pruning, and HF Hub publishing.
- [`src/kestrel/tracking/`](src/kestrel/tracking/) — DagsHub MLflow logger, run-resume & merge helpers, and remote-first metric loader.
- [`src/kestrel/metrics/`](src/kestrel/metrics/) — Pre-flight gradient/leakage checks, effective rank (`eRank`), stratified token losses, and power-law `PlateauTracker`.
- [`notebooks/01_dataset_audit.ipynb`](notebooks/01_dataset_audit.ipynb) — Test-set-blind corpus audit and BERT topic map.
- [`notebooks/train-kestral.ipynb`](notebooks/train-kestral.ipynb) — Executed pretraining, DagsHub comparison, deep diagnostics, and final ranking notebook.
- [`docs/architectures.md`](docs/architectures.md) — Architecture diagrams and two-stage evaluation plan vs. GPT-2 XL.

---

## Quickstart

### 1. Install

```bash
uv sync --extra train
# Run unit tests
pytest -v
```

### 2. Load the Winning Checkpoint (`Kestrel-700M-MoE-16`)

```python
import torch
from transformers import AutoModelForCausalLM
import kestrel.models  # registers KestrelConfig / KestrelForCausalLM with HF Auto classes

model = AutoModelForCausalLM.from_pretrained("MohammedKamal23/kestrel-700m-moe16").eval()
```

### 3. Train or Scale Up via CLI

```bash
# Single GPU
python -m kestrel.train \
  --train-config configs/train/climbmix_pretrain.json \
  --model-config configs/model/kestrel_700m_moe16.json \
  --set max_steps=5000

# 2x GPU DDP (e.g. Kaggle T4 x2 or RunPod)
torchrun --standalone --nproc_per_node=2 -m kestrel.train \
  --train-config configs/train/climbmix_pretrain.json \
  --model-config configs/model/kestrel_700m_moe16.json \
  --set gradient_checkpointing=true --set micro_batch_size=2 --set grad_accum_steps=16
```

### 4. Reproduce the Bake-Off Charts Locally

Copy [`.env.sample`](.env.sample) to `.env`, open [`notebooks/train-kestral.ipynb`](notebooks/train-kestral.ipynb), and click **Run All**. `COMPARE_ONLY` defaults to `True` locally, so it skips training and pulls all finished runs straight from DagsHub to regenerate the plots and ranking scorecard.
