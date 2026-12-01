"""Independent LoRA adapters over a frozen language model."""

import math
import torch
from torch import nn


class AgentLinear(nn.Module):

    def __init__(self, base, agents, rank, alpha):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.rank = rank
        self.scale = alpha / rank
        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        self.active = None
        for agent in agents:
            self.add_agent(agent)

    def add_agent(self, name, source=None):
        if name in self.lora_A:
            raise ValueError(f"Adapter already exists: {name}")
        device = self.base.weight.device
        if source is None:
            a = torch.empty(
                self.rank, self.base.in_features, dtype=torch.float32, device=device
            )
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            b = torch.zeros(
                self.base.out_features, self.rank, dtype=torch.float32, device=device
            )
        else:
            a = self.lora_A[source].detach().clone()
            b = self.lora_B[source].detach().clone()
        self.lora_A[name] = nn.Parameter(a)
        self.lora_B[name] = nn.Parameter(b)

    def forward(self, x):
        output = self.base(x)
        if self.active is None:
            return output
        a, b = (self.lora_A[self.active], self.lora_B[self.active])
        delta = x.float() @ a.T @ b.T
        return output + (self.scale * delta).to(output.dtype)


class AgentBank:

    def __init__(self, model, tokenizer, agents, rank=8, alpha=16):
        self.model, self.tokenizer = (model, tokenizer)
        self.agents = list(agents)
        self.model.requires_grad_(False)
        self.layers = []
        for parent in list(model.modules()):
            for name, child in list(parent.named_children()):
                if name in {"q_proj", "k_proj", "v_proj", "o_proj"} and isinstance(
                    child, nn.Linear
                ):
                    wrapped = AgentLinear(child, agents, rank, alpha)
                    setattr(parent, name, wrapped)
                    self.layers.append(wrapped)
        if not self.layers:
            raise ValueError("No supported attention projection modules found")
        self.model.eval()

    @property
    def device(self):
        return next(self.model.parameters()).device

    def activate(self, agent):
        if agent is not None and agent not in self.agents:
            raise KeyError(agent)
        for layer in self.layers:
            layer.active = agent

    def parameters(self):
        return [p for name, p in self.model.named_parameters() if ".lora_" in name]

    def state_dict(self):
        return {
            name: value.detach().cpu().clone()
            for name, value in self.model.state_dict().items()
            if ".lora_" in name
        }

    def load_state_dict(self, state):
        expected = self.state_dict()
        if state.keys() != expected.keys() or any(
            (state[k].shape != expected[k].shape for k in state)
        ):
            raise ValueError("Adapter checkpoint keys/shapes do not match this graph")
        self.model.load_state_dict(state, strict=False)

    def prompt_ids(self, prompt, maximum):
        ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        if len(ids) > maximum:
            raise ValueError("Prompt exceeds the configured input token limit")
        return ids
