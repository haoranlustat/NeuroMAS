"""Construct the frozen backbone and its per-agent adapters."""

import random

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .adapters import AgentBank


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Graph:
    def __init__(self, bank, config):
        self.bank = bank
        self.config = config.validate()
        self.unadapted = False

    def parameters(self):
        return self.bank.parameters()


def build_graph(config):
    config.validate()
    seed_all(config.seed)
    if config.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name,
        revision=config.revision,
        trust_remote_code=False,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        revision=config.revision,
        trust_remote_code=False,
        torch_dtype=getattr(torch, config.dtype),
        attn_implementation="eager",
    )
    model.to(config.device)
    agents = ["output"] if config.method == "single" else ["l0_n0", "l1_n0", "output"]
    bank = AgentBank(model, tokenizer, agents, config.rank, config.alpha)
    graph = Graph(bank, config)
    graph.bank.model.config._attn_implementation = "sdpa"
    return graph
