"""ARC training configuration."""

from dataclasses import asdict, dataclass, field
import hashlib
import json


@dataclass
class Config:
    method: str = "nma3"
    model_name: str = "Qwen/Qwen3-0.6B"
    revision: str = "c1899de289a04d12100db370d81485cdf75e47ca"
    device: str = "cuda"
    dtype: str = "float16"
    seed: int = 42
    widths: list[int] = field(default_factory=lambda: [1, 1])
    rank: int = 8
    alpha: float = 16.0
    learning_rate: float = 2e-5
    ema_decay: float = 0.9
    grad_clip: float = 1.0
    temperature: float = 1.0
    answer_format: str = "Answer with A, B, C, or D.\nAnswer:"
    max_new_tokens: int = 200
    max_final_tokens: int = 200
    max_input_tokens: int = 2048
    steps: int = 300
    eval_every: int = 100
    eval_batch_size: int = 16
    checkpoint_every: int = 25
    data_dir: str = "data/arc"
    output_dir: str = "runs/nma3"

    @property
    def protocol(self):
        return "single" if self.method == "single" else "neuromas"

    def validate(self):
        if self.method not in {"nma3", "single"} or self.seed != 42:
            raise ValueError("Choose nma3 or single with seed 42")
        expected = ([1, 1], 8, 16.0) if self.method == "nma3" else ([1], 24, 48.0)
        if (self.widths, self.rank, self.alpha) != expected:
            raise ValueError("Topology and LoRA settings do not match the method")
        if self.dtype not in {"float16", "float32"}:
            raise ValueError("dtype must be float16 or float32")
        for name in (
            "steps",
            "eval_every",
            "eval_batch_size",
            "checkpoint_every",
            "max_new_tokens",
            "max_final_tokens",
            "max_input_tokens",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if (
            not 0 <= self.ema_decay < 1
            or self.temperature <= 0
            or self.learning_rate <= 0
        ):
            raise ValueError("Invalid optimizer or generation configuration")
        return self

    def signature(self):
        values = asdict(self)
        for key in ("data_dir", "output_dir"):
            values.pop(key)
        return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def configuration(method, **kwargs):
    if method == "single":
        return Config(
            method=method, widths=[1], rank=24, alpha=48.0, **kwargs
        ).validate()
    return Config(method=method, **kwargs).validate()
