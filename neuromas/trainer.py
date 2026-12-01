"""Joint reward-weighted updates with a previous-reward EMA baseline."""

from dataclasses import asdict
from pathlib import Path
import os
import random
import numpy as np
import torch
from .policy import log_probs_batch


def atomic_save(payload, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


class Trainer:

    def __init__(self, graph, data_fingerprint):
        self.graph, self.config = (graph, graph.config)
        self.data_fingerprint = data_fingerprint
        self.params = graph.parameters()
        self.parameter_ids = [id(p) for p in self.params]
        self.optimizer = torch.optim.AdamW(
            self.params, lr=self.config.learning_rate, weight_decay=0.0
        )
        self.step = 0
        self.baseline = 0.0
        self.best_dev = -1.0
        self.order = None
        self.batch_size = 1
        self.microbatch = 1
        self.normalization = "token_mean"
        self.seen_examples = 0

    def update_batch(self, traces, rewards):
        n = len(traces)
        nodes = len(self.graph.bank.agents)
        if not 0 < n <= self.batch_size or len(rewards) != n:
            raise ValueError("Invalid batch cardinality")
        if any((not 0 <= r <= 1 for r in rewards)):
            raise ValueError("Invalid reward")
        if any((t["routes"] or len(t["calls"]) != nodes for t in traces)):
            raise ValueError("Unexpected topology")
        if [id(p) for p in self.graph.parameters()] != self.parameter_ids:
            raise RuntimeError("Parameters changed after optimizer construction")
        before = self.baseline
        advantages = (
            torch.tensor(rewards, dtype=torch.float32, device=self.graph.bank.device)
            - before
        )
        self.optimizer.zero_grad(set_to_none=True)
        value = 0.0
        for node in range(nodes):
            for start in range(0, n, self.microbatch):
                calls = [
                    t["calls"][node] for t in traces[start : start + self.microbatch]
                ]
                lp = log_probs_batch(self.graph.bank, calls, self.config.temperature)
                if self.normalization == "token_mean":
                    lp = lp / torch.tensor(
                        [len(c["output_ids"]) for c in calls], device=lp.device
                    )
                loss = -(advantages[start : start + len(calls)] * lp).sum() / n
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite loss")
                loss.backward()
                value += float(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(
            self.params, self.config.grad_clip, error_if_nonfinite=True
        )
        self.optimizer.step()
        if not all((torch.isfinite(p).all() for p in self.params)):
            raise FloatingPointError("Nonfinite parameters")
        mean = sum(rewards) / n
        self.baseline = (
            self.config.ema_decay * before + (1 - self.config.ema_decay) * mean
        )
        self.step += 1
        self.seen_examples += n
        return dict(
            step=self.step,
            seen_examples=self.seen_examples,
            batch_examples=n,
            reward_mean=mean,
            baseline_before=before,
            baseline=self.baseline,
            loss=value,
            grad_norm=float(norm),
            **{
                k: sum((t["cost"][k] for t in traces))
                for k in ["llm_calls", "input_tokens", "output_tokens"]
            },
        )

    def save(self, path, weights_only=False):
        payload = dict(
            config=asdict(self.config),
            signature=self.config.signature(),
            data_fingerprint=self.data_fingerprint,
            model_commit=getattr(self.graph.bank.model.config, "_commit_hash", None),
            adapters=self.graph.bank.state_dict(),
            step=self.step,
            seen_examples=self.seen_examples,
            baseline=self.baseline,
            best_dev=self.best_dev,
            order=self.order,
        )
        if not weights_only:
            payload.update(
                optimizer=self.optimizer.state_dict(),
                python_rng=random.getstate(),
                numpy_rng=np.random.get_state(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=(
                    torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available()
                    else None
                ),
            )
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        atomic_save(payload, path)

    def load(self, path):
        payload = torch.load(
            path, map_location=self.graph.bank.device, weights_only=False
        )
        if payload["signature"] != self.config.signature():
            raise ValueError("Checkpoint configuration differs")
        if payload["data_fingerprint"] != self.data_fingerprint:
            raise ValueError("Checkpoint data differs")
        if payload["model_commit"] != getattr(
            self.graph.bank.model.config, "_commit_hash", None
        ):
            raise ValueError("Checkpoint backbone revision differs")
        self.graph.bank.load_state_dict(payload["adapters"])
        self.optimizer.load_state_dict(payload["optimizer"])
        for name in ("step", "seen_examples", "baseline", "best_dev", "order"):
            setattr(self, name, payload[name])
        random.setstate(payload["python_rng"])
        np.random.set_state(payload["numpy_rng"])
        torch.set_rng_state(payload["torch_rng"].cpu())
        if payload["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([state.cpu() for state in payload["cuda_rng"]])
