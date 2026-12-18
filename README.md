<div align="center">

# NeuroMAS

**Multi-Agent Systems as Neural Networks with Joint Reinforcement Learning**

[Haoran Lu](https://haoranlustat.github.io), [Luyang Fang](https://luyangfang.github.io), [Wenxuan Zhong](https://zhonglabuga.github.io), [Ping Ma](https://bdalpingio.github.io)

[![arXiv](https://img.shields.io/badge/arXiv-2605.16757-b31b1b.svg)](https://arxiv.org/abs/2605.16757)
[![Venue](https://img.shields.io/badge/STAI--X-2026-1f6feb.svg)](https://arxiv.org/abs/2605.16757)
[![Python](https://img.shields.io/badge/Python-3.12-3776ab.svg?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Discussions](https://img.shields.io/badge/GitHub-Discussions-181717.svg?logo=github)](https://github.com/haoranlustat/NeuroMAS/discussions)

🏆 Paper Award Honorable Mention, STAI-X 2026

</div>

---

## Overview

NeuroMAS connects language-model agents through text messages and trains their
independent LoRA adapters with a shared terminal reward. This repository contains
NeuroMAS-3 and a parameter-matched Single-LLM RL baseline on ARC-Challenge.

**Contents**

- [Installation](#installation)
- [Data preparation](#data-preparation)
- [Training and evaluation](#training-and-evaluation)
- [Method details](#method-details)
- [CPU tests](#cpu-tests)
- [Code layout](#code-layout)
- [Questions and feedback](#questions-and-feedback)
- [Citation](#citation)

## Installation

Use Python 3.12 and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data preparation

```bash
python prepare_data.py
```

The script downloads a pinned revision of
[ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) and reconstructs
the ordered examples listed in `data/arc_ids.json`:

| Split | Examples |
|---|---|
| Training | 300 |
| Development | 30 |
| Test | 200 |

Answer labels are mapped to A–D by their original choice positions. Source and
output checksums are verified.

## Training and evaluation

```bash
python run.py --method nma3     # NeuroMAS-3
python run.py --method single   # Single-LLM RL baseline
```

Both commands use Qwen3-0.6B, seed 42, and 300 single-example updates in the fixed
training order. Development evaluation runs every 100 updates. The earliest
checkpoint with the highest development accuracy is selected for test evaluation.

> [!TIP]
> Re-running a command resumes its saved training checkpoint; completed runs are
> left intact. Use `--output PATH` for a separate run directory.

## Method details

**Architecture.** NeuroMAS-3 has two sequential agents and a final aggregation
agent. The first agent sends a text message to the second; the aggregation agent
receives the outputs of both.

| Method | Agents | LoRA per agent |
|---|---|---|
| NeuroMAS-3 | 2 sequential + 1 aggregation | rank 8, alpha 16 |
| Single-LLM RL | 1 | rank 24, alpha 48 |

**Generation.** Training and evaluation use greedy generation with a 200-token
limit per call. Prompts use raw text, without a chat template.

**Joint training.** Training sums the agents' mean token log probabilities,
weighted by the final-answer reward minus the previous EMA baseline. A joint AdamW
update follows global gradient clipping. The backbone is frozen, and dropout is
disabled.

Configuration is defined in `neuromas/config.py`. Checkpoints, predictions, and
run metrics are written to the selected output directory.

## CPU tests

```bash
CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -v
```

The tests use a small, locally initialized Qwen3 model. They exercise answer
extraction, text routing, adapter updates, checkpoint continuation, and the full
training/development/test workflow without downloading models or datasets.

## Code layout

| File | Purpose |
|---|---|
| `run.py` | Training and evaluation command |
| `prepare_data.py` | Fixed-ID ARC data preparation |
| `neuromas/adapters.py` | Independent per-agent LoRA parameters |
| `neuromas/text.py` | Prompts and text-message routing |
| `neuromas/policy.py` | Generation and token log probabilities |
| `neuromas/scoring.py` | Final-answer extraction |
| `neuromas/trainer.py` | Joint updates and checkpoints |
| `neuromas/experiment.py` | Training, model selection, and evaluation |

## Questions and feedback

We welcome questions about the method, the code, or reproducing the results.
Please feel free to start a thread in
[GitHub Discussions](https://github.com/haoranlustat/NeuroMAS/discussions);
we will be glad to help. For bug reports, please open an
[issue](https://github.com/haoranlustat/NeuroMAS/issues). Feel free to contact us
at [haoranlu@fas.harvard.edu](mailto:haoranlu@fas.harvard.edu).

## Citation

If you find NeuroMAS useful in your research, please consider citing our paper:

[NeuroMAS: Multi-Agent Systems as Neural Networks with Joint Reinforcement Learning](https://proceedings.mlr.press/v335/lu26b.html).
Haoran Lu, Luyang Fang, Wenxuan Zhong, Ping Ma. *Proceedings of the First Conference on Statistics and Trustworthy AI for Cross (X)-Domain Acceleration*, PMLR 335:611-623, 2026.

```bibtex
@InProceedings{pmlr-v335-lu26b,
  title = {NeuroMAS: Multi-Agent Systems as Neural Networks with Joint Reinforcement Learning},
  author = {Lu, Haoran and Fang, Luyang and Zhong, Wenxuan and Ma, Ping},
  booktitle = {Proceedings of the First Conference on Statistics and Trustworthy AI for Cross (X)-Domain Acceleration},
  pages = {611--623},
  year = {2026},
  editor = {Zheng, Tian and Zhang, Linjun},
  volume = {335},
  series = {Proceedings of Machine Learning Research},
  month = {01 Aug},
  publisher = {PMLR},
  url = {https://proceedings.mlr.press/v335/lu26b.html}
}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
