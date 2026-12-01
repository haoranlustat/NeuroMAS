"""Batched text rollouts and completion-token log probabilities."""

from dataclasses import replace
from types import SimpleNamespace
import torch
from .text import node_prompt, sum_prompt, parse_sections


@torch.no_grad()
def generate_batch(bank, agent, prompts, cfg, training):
    bank.activate(agent)
    ids = [bank.prompt_ids(p, cfg.max_input_tokens) for p in prompts]
    width = max(map(len, ids))
    pad = bank.tokenizer.pad_token_id
    inputs = torch.full((len(ids), width), pad, dtype=torch.long, device=bank.device)
    mask = torch.zeros_like(inputs)
    for i, row in enumerate(ids):
        inputs[i, -len(row) :] = torch.tensor(row, device=bank.device)
        mask[i, -len(row) :] = 1
    kwargs = dict(do_sample=training)
    if training:
        kwargs.update(temperature=cfg.temperature, top_k=0, top_p=1.0)
    output = bank.model.generate(
        input_ids=inputs,
        attention_mask=mask,
        **kwargs,
        max_new_tokens=cfg.max_new_tokens,
        pad_token_id=pad,
        eos_token_id=bank.tokenizer.eos_token_id,
        use_cache=True,
    )
    rows = output[:, width:].tolist()
    calls = []
    eos = bank.tokenizer.eos_token_id
    for prompt_ids, tokens in zip(ids, rows):
        if eos in tokens:
            tokens = tokens[: tokens.index(eos) + 1]
        calls.append(
            dict(
                agent=agent,
                prompt_ids=prompt_ids,
                output_ids=tokens,
                text=bank.tokenizer.decode(tokens, skip_special_tokens=True),
            )
        )
    return calls


def log_probs_batch(bank, calls, temperature=1.0):
    if not calls:
        raise ValueError("Empty batch")
    agents = {c["agent"] for c in calls}
    if len(agents) != 1:
        raise ValueError("One active adapter per batch is required")
    bank.activate(next(iter(agents)))
    total = [c["prompt_ids"] + c["output_ids"] for c in calls]
    width = max(map(len, total))
    first = min((len(c["prompt_ids"]) - 1 for c in calls))
    if first < 0:
        raise ValueError("Empty prompt")
    ids = torch.full(
        (len(calls), width),
        bank.tokenizer.pad_token_id,
        dtype=torch.long,
        device=bank.device,
    )
    mask = torch.zeros_like(ids)
    batchidx = []
    positions = []
    targets = []
    for i, (row, c) in enumerate(zip(total, calls)):
        if not c["output_ids"]:
            raise ValueError("Empty completion")
        ids[i, : len(row)] = torch.tensor(row, device=bank.device)
        mask[i, : len(row)] = 1
        batchidx.extend([i] * len(c["output_ids"]))
        positions.extend(range(len(c["prompt_ids"]) - 1 - first, len(row) - 1 - first))
        targets.extend(c["output_ids"])
    logits = bank.model(
        input_ids=ids,
        attention_mask=mask,
        use_cache=False,
        logits_to_keep=width - first,
    ).logits
    batchidx = torch.tensor(batchidx, device=bank.device)
    positions = torch.tensor(positions, device=bank.device)
    targets = torch.tensor(targets, device=bank.device)
    chosen = logits[batchidx, positions].float() / temperature
    values = torch.log_softmax(chosen, -1).gather(-1, targets[:, None]).squeeze(-1)
    return torch.zeros(len(calls), device=bank.device).scatter_add(0, batchidx, values)


def rollout(graph, questions, training=False):
    cfg = graph.config
    task = SimpleNamespace(kind="mcq", answer_format=cfg.answer_format)
    if cfg.protocol == "single":
        calls = generate_batch(
            graph.bank,
            None if graph.unadapted else "output",
            [f"{q}\n\n{cfg.answer_format}" for q in questions],
            replace(cfg, max_new_tokens=cfg.max_final_tokens),
            training,
        )
        for c in calls:
            c["incoming_agents"] = []
        return [
            dict(
                calls=[c],
                routes=[],
                text=c["text"],
                cost=dict(
                    llm_calls=1,
                    input_tokens=len(c["prompt_ids"]),
                    output_tokens=len(c["output_ids"]),
                ),
            )
            for c in calls
        ]
    traces = [[] for _ in questions]
    previous = [[] for _ in questions]
    for layer, width in enumerate(cfg.widths):
        current = [[] for _ in questions]
        last = layer == len(cfg.widths) - 1
        for node in range(width):
            prompts = [
                node_prompt(
                    task,
                    cfg.widths,
                    layer,
                    node,
                    q,
                    [(layer - 1, j, c["sections"][node]) for j, c in enumerate(prev)],
                )
                for q, prev in zip(questions, previous)
            ]
            calls = generate_batch(
                graph.bank,
                f"l{layer}_n{node}",
                prompts,
                replace(cfg, max_new_tokens=cfg.max_final_tokens) if last else cfg,
                training,
            )
            for i, c in enumerate(calls):
                c["incoming_agents"] = [x["agent"] for x in previous[i]]
                c["sections"], c["section_format_found"] = (
                    parse_sections(c["text"], cfg.widths[layer + 1])
                    if not last
                    else (None, False)
                )
                current[i].append(c)
                traces[i].append(c)
        previous = current
    prompts = []
    for q, calls, last in zip(questions, traces, previous):
        chosen = calls
        text = "\n".join(
            (f"[N{calls.index(c) + 1}]: {c['text'][:250]}" for c in chosen)
        )
        prompts.append(sum_prompt(task, cfg.widths, q, text))
    finals = generate_batch(
        graph.bank,
        "output",
        prompts,
        replace(cfg, max_new_tokens=cfg.max_final_tokens),
        training,
    )
    results = []
    for calls, last, final in zip(traces, previous, finals):
        final["incoming_agents"] = [c["agent"] for c in calls]
        calls.append(final)
        results.append(
            dict(
                calls=calls,
                routes=[],
                text=final["text"],
                cost=dict(
                    llm_calls=len(calls),
                    input_tokens=sum((len(c["prompt_ids"]) for c in calls)),
                    output_tokens=sum((len(c["output_ids"]) for c in calls)),
                ),
            )
        )
    return results
