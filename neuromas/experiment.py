"""Train, select on development data, and evaluate the selected checkpoint."""

from dataclasses import asdict
from pathlib import Path
import json
import time

import torch

from .model import build_graph
from .policy import rollout
from .scoring import parse_abcd
from .trainer import Trainer

COST_KEYS = ("llm_calls", "input_tokens", "output_tokens")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def synchronize(graph):
    if graph.bank.device.type == "cuda":
        torch.cuda.synchronize()


def evaluate(graph, examples):
    rows = []
    started = time.perf_counter()
    for offset in range(0, len(examples), graph.config.eval_batch_size):
        batch = examples[offset : offset + graph.config.eval_batch_size]
        traces = rollout(graph, [example.question for example in batch], False)
        synchronize(graph)
        for example, trace in zip(batch, traces, strict=True):
            parsed = parse_abcd(trace["text"])
            rows.append(
                dict(
                    id=example.id,
                    gold=example.answer,
                    prediction=trace["text"],
                    parsed=parsed,
                    correct=parsed == example.answer,
                    cost=trace["cost"],
                )
            )
    correct = sum(row["correct"] for row in rows)
    return dict(
        n=len(rows),
        correct=correct,
        accuracy=correct / len(rows),
        rows=rows,
        unparsed=sum(row["parsed"] is None for row in rows),
        seconds=time.perf_counter() - started,
        **{key: sum(row["cost"][key] for row in rows) for key in COST_KEYS},
    )


def run(config, splits, fingerprint, graph=None):
    config.validate()
    directory = Path(config.output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    run_config = dict(config=asdict(config), data_fingerprint=fingerprint)
    config_file = directory / "config.json"
    if config_file.exists() and json.loads(config_file.read_text()) != run_config:
        raise ValueError("Output directory contains a different configuration")
    write_json(config_file, run_config)
    result_file = directory / "result.json"
    if result_file.exists():
        return json.loads(result_file.read_text())
    if config.steps > len(splits["train"]):
        raise ValueError("Training steps exceed the fixed example order")
    started = time.perf_counter()
    graph = graph or build_graph(config)
    trainer = Trainer(graph, fingerprint)
    trainer.order = list(range(len(splits["train"])))
    latest = directory / "latest.pt"
    best = directory / "best.pt"
    metrics = directory / "train.jsonl"
    dev_steps = list(range(config.eval_every, config.steps + 1, config.eval_every))
    if config.steps not in dev_steps:
        dev_steps.append(config.steps)

    def check_dev():
        path = directory / f"dev_step{trainer.step:04d}.json"
        if path.exists():
            result = json.loads(path.read_text())
        else:
            result = evaluate(graph, splits["dev"])
            write_json(path, result)
        if result["accuracy"] > trainer.best_dev:
            trainer.best_dev = result["accuracy"]
            trainer.save(best, weights_only=True)
        trainer.save(latest)

    if latest.exists():
        trainer.load(latest)
        if trainer.step in dev_steps:
            check_dev()
    else:
        trainer.save(latest)
    while trainer.step < config.steps:
        example = splits["train"][trainer.order[trainer.seen_examples]]
        step_started = time.perf_counter()
        trace = rollout(graph, [example.question], False)[0]
        parsed = parse_abcd(trace["text"])
        metric = trainer.update_batch([trace], [float(parsed == example.answer)])
        synchronize(graph)
        metric.update(
            id=example.id,
            gold=example.answer,
            prediction=trace["text"],
            parsed=parsed,
            seconds=time.perf_counter() - step_started,
        )
        with metrics.open("a") as stream:
            stream.write(json.dumps(metric) + "\n")
        if trainer.step % config.checkpoint_every == 0:
            trainer.save(latest)
        if trainer.step in dev_steps:
            check_dev()
        print(
            json.dumps({key: metric[key] for key in ("step", "reward_mean", "loss")}),
            flush=True,
        )

    dev_curve = []
    for step in dev_steps:
        point = json.loads((directory / f"dev_step{step:04d}.json").read_text())
        dev_curve.append(
            dict(
                step=step,
                n=point["n"],
                correct=point["correct"],
                accuracy=point["accuracy"],
            )
        )
    selected = max(dev_curve, key=lambda point: point["accuracy"])
    weights = torch.load(best, map_location="cpu", weights_only=False)
    if (
        weights["step"] != selected["step"]
        or weights["data_fingerprint"] != fingerprint
    ):
        raise ValueError("Selected checkpoint differs from development selection")
    graph.bank.load_state_dict(weights["adapters"])
    del weights, trainer
    test_file = directory / "test.json"
    if test_file.exists():
        test = json.loads(test_file.read_text())
        if test["selected_step"] != selected["step"]:
            raise ValueError("Test checkpoint differs")
    else:
        test = evaluate(graph, splits["test"])
        test["selected_step"] = selected["step"]
        write_json(test_file, test)
    train_rows = [
        json.loads(line) for line in metrics.read_text().splitlines() if line.strip()
    ]
    result = dict(
        method=config.method,
        seed=config.seed,
        completed_steps=config.steps,
        selected_step=selected["step"],
        best_dev=selected["accuracy"],
        dev_curve=dev_curve,
        data_fingerprint=fingerprint,
        trainable_parameters=sum(p.numel() for p in graph.parameters()),
        total_nodes=len(graph.bank.agents),
        active_nodes=len(graph.bank.agents),
        calls_per_question=len(graph.bank.agents),
        test={key: value for key, value in test.items() if key != "rows"},
        train_cost={
            key: sum(row[key] for row in train_rows) for key in (*COST_KEYS, "seconds")
        },
        elapsed_seconds=time.perf_counter() - started,
    )
    write_json(result_file, result)
    return result
