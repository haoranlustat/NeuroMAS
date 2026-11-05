# NeuroMAS: Multi-Agent Systems as Neural Networks with Joint Reinforcement Learning

<p align="center">
  <a href="https://arxiv.org/abs/2605.16757"><img src="https://img.shields.io/badge/arXiv-2605.16757-b31b1b.svg" alt="arXiv"></a>
  <a href="https://openreview.net/pdf?id=psCz7NClif"><img src="https://img.shields.io/badge/Paper-OpenReview-8c1b13.svg" alt="OpenReview paper"></a>
  <a href="https://huggingface.co/papers/2605.16757"><img src="https://img.shields.io/badge/%F0%9F%A4%97-HF%20Papers-ffd21e.svg" alt="Hugging Face Papers"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT license"></a>
</p>

**Haoran Lu, Luyang Fang, Wenxuan Zhong, Ping Ma**

Published in the Proceedings of *The First Conference on Statistics and Trustworthy AI for Cross (X)-Domain Acceleration* (**STAI-X 2026**). **Paper Award Honorable Mention.**

[Paper (OpenReview)](https://openreview.net/pdf?id=psCz7NClif) · [arXiv](https://arxiv.org/abs/2605.16757) · [Hugging Face Papers](https://huggingface.co/papers/2605.16757)

NeuroMAS treats a multi-agent language system as a trainable, scalable, neural-network-like architecture. Language-agent nodes are connected by text-carrying edges: each node receives the task input and upstream messages, generates text for downstream nodes, and the whole architecture is optimized jointly with REINFORCE using only the final task reward.

<p align="center">
  <img src="assets/neuromas_overview.png" alt="NeuroMAS overview" width="85%">
</p>

Nodes are **role-free but structure-aware**: no node is hand-assigned a role such as planner, critic, or verifier. Each node only knows its position in the topology and the required message format, while its functional specialization emerges from reward-driven training. Larger systems are built by **progressive growth**: a small trained topology is expanded and further trained, which is more reliable than training large topologies from scratch.

This repository is a minimal reference implementation: one entry point that trains and evaluates NeuroMAS on a frozen Qwen3-0.6B backbone with per-node LoRA adapters.

## Release status

| Item | Status |
|---|---|
| Minimal reference implementation (Qwen3-0.6B backbone, per-node LoRA adapters, REINFORCE, progressive growth) | Available |
| Full experiment code and configurations | Coming soon |
| Trained model weights (LoRA adapters) | Coming soon |

## Installation

```bash
pip install -r requirements.txt
```

The backbone model and all datasets are pulled automatically from the Hugging Face Hub on first use — no manual downloads or credentials needed. A single GPU with ~32 GB of VRAM is sufficient: one backbone is loaded at a time, and node adapters are swapped in and out as LoRA weight dicts.

## Quick start

```bash
# Fast smoke test (tiny budgets, just verifies the pipeline end to end)
SMOKE=1 python run.py --task navigate --size 3

# Train and evaluate NeuroMAS-3 on ARC-Challenge
python run.py --task arc --size 3

# Full progressive growth (NeuroMAS-3 -> -5 -> -7) on Algebra
python run.py --task algebra --size 7
```

`--size` is the number of LLM calls per query (the paper's NeuroMAS-3 / -5 / -7). Requesting `--size 7` runs the whole growth chain and reports the accuracy of every stage. Results accumulate in `results/results.json`.

## Benchmarks

| `--task` | Dataset | Answer type |
|---|---|---|
| `arc` | ARC-Challenge | multiple choice |
| `navigate` | BBH-Navigate | yes / no |
| `algebra` | MMLU abstract algebra | multiple choice |
| `physics` | MMLU college physics | multiple choice |
| `medicine` | MMLU professional medicine | multiple choice |
| `humaneval` | HumanEval (trained on MBPP) | code, unit-test reward |

> **Security note.** The HumanEval reward executes model-generated code in a subprocess guarded only by a wall-clock timeout — this is *not* a security sandbox. Run code-generation experiments inside an isolated environment (container / VM / restricted user).

## How it works

1. **Forward pass.** The query enters every first-layer node. Each node generates a structured text output; a deterministic parser routes per-recipient sections (`TO #k: ...`) to the next layer. An output aggregation node reads the final messages and produces the answer.
2. **Training.** Every node is a stochastic policy with its own LoRA adapter over the shared frozen backbone. All nodes receive the same binary terminal reward (answer correctness, or unit-test pass for code) and are updated with REINFORCE using a per-node EMA baseline. There are no intermediate labels or role-specific rewards.
3. **Progressive growth.** NeuroMAS-3 (topology `[1, 1]` + aggregator) is trained first. It is then grown to NeuroMAS-5 (`[2, 2]`) and NeuroMAS-7 (`[2, 2, 2]`): inherited nodes keep their trained adapters (and are frozen during the next stage), newly added nodes are initialized fresh, and training continues with the same reward.

## Repository layout

| File | Role |
|---|---|
| `run.py` | Entry point: train + evaluate NeuroMAS on one benchmark |
| `engine.py` | NeuroMAS core: adapter swapping, structure-aware role-free prompts, section-routed messages, REINFORCE, progressive growth |
| `tasks.py` | The six benchmarks behind one `Task` interface (loader, answer format, reward) |
| `llm.py` | Backbone loading, greedy generation, per-token log-probs for REINFORCE |
| `config.py` | Hyperparameters (model, LoRA, optimisation, eval protocol, RL schedule) |

## Citation

```bibtex
@inproceedings{lu2026neuromas,
  title     = {NeuroMAS: Multi-Agent Systems as Neural Networks with Joint Reinforcement Learning},
  author    = {Lu, Haoran and Fang, Luyang and Zhong, Wenxuan and Ma, Ping},
  booktitle = {STAI-X},
  year      = {2026}
}
```

## License

MIT — see [LICENSE](LICENSE).
