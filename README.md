# NeuroMAS

NeuroMAS connects language-model agents through text messages and trains their
independent LoRA adapters with a shared terminal reward. This repository contains
NeuroMAS-3 and a parameter-matched Single-LLM RL baseline on ARC-Challenge.

## Install

Use Python 3.12 and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Prepare data

```bash
python prepare_data.py
```

The script downloads a pinned revision of
[ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) and reconstructs
the ordered examples listed in `data/arc_ids.json`: 300 training examples,
30 development examples, and 200 test examples. Answer labels are mapped to A–D
by their original choice positions. Source and output checksums are verified.

## Train and evaluate

```bash
python run.py --method nma3
python run.py --method single
```

Both commands use Qwen3-0.6B, seed 42, and 300 single-example updates in the fixed
training order. Development evaluation runs every 100 updates. The earliest
checkpoint with the highest development accuracy is selected for test evaluation.
Re-running a command resumes its saved training checkpoint; completed runs are
left intact. Use `--output PATH` for a separate run directory.

NeuroMAS-3 has two sequential agents and a final aggregation agent. The first
agent sends a text message to the second; the aggregation agent receives the
outputs of both. Each agent has a rank-8 LoRA adapter with alpha 16. The single
model has a rank-24 adapter with alpha 48.

Training and evaluation use greedy generation with a 200-token limit per call.
Prompts use raw text, without a chat template. Training sums the agents' mean
token log probabilities, weighted by the final-answer reward minus the previous
EMA baseline. A joint AdamW update follows global gradient clipping. The backbone
is frozen, and dropout is disabled.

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

## Paper

[NeuroMAS: Multi-Agent Systems as Neural Networks with Joint Reinforcement Learning](https://arxiv.org/abs/2605.16757)

```bibtex
@inproceedings{lu2026neuromas,
  title = {NeuroMAS: Multi-Agent Systems as Neural Networks with Joint Reinforcement Learning},
  author = {Lu, Haoran and Fang, Luyang and Zhong, Wenxuan and Ma, Ping},
  booktitle = {STAI-X},
  year = {2026}
}
```

## License

MIT. See [LICENSE](LICENSE).
