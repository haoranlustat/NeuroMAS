"""Small local language model fixtures; no downloads are required."""

from dataclasses import replace

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from neuromas.adapters import AgentBank
from neuromas.config import configuration
from neuromas.data import Example
from neuromas.model import Graph, seed_all


def tokenizer():
    words = [
        "<pad>",
        "</s>",
        "<unk>",
        "A",
        "B",
        "C",
        "D",
        "TO",
        "#",
        ":",
        "Answer",
        "Question",
        "one",
        "two",
        "three",
        "four",
    ]
    backend = Tokenizer(
        WordLevel({word: i for i, word in enumerate(words)}, unk_token="<unk>")
    )
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", eos_token="</s>", unk_token="<unk>"
    )


def tiny_model():
    config = Qwen3Config(
        vocab_size=16,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=512,
        bos_token_id=None,
        eos_token_id=1,
        pad_token_id=0,
        tie_word_embeddings=False,
    )
    return Qwen3ForCausalLM(config)


def graph(method, output):
    config = replace(
        configuration(method, output_dir=str(output)),
        model_name="tiny-qwen3",
        revision="local",
        device="cpu",
        dtype="float32",
        steps=2,
        eval_every=1,
        checkpoint_every=1,
        eval_batch_size=2,
        max_new_tokens=3,
        max_final_tokens=3,
        max_input_tokens=256,
    )
    seed_all(config.seed)
    model = tiny_model()
    agents = ["output"] if method == "single" else ["l0_n0", "l1_n0", "output"]
    bank = AgentBank(model, tokenizer(), agents, config.rank, config.alpha)
    model.config._attn_implementation = "sdpa"
    return Graph(bank, config)


def examples():
    return {
        split: [
            Example(
                f"{split}_{i}",
                f"Question {word}?\nA. one\nB. two\nC. three\nD. four",
                "A",
            )
            for i, word in enumerate(("one", "two"))
        ]
        for split in ("train", "dev", "test")
    }
