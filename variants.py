"""Variants for the leave-one-out ablation.

Every variant starts from the full model and changes one thing.
All variants share the same training config and seed,
so the difference in val loss shows what that one component adds.
"""

from dataclasses import replace
from typing import Any

from gpt import ModelConfig, TrainConfig

# the hyperparameters of Karpathy's nanoGPT Shakespeare run
FULL_MODEL: dict[str, Any] = {
    "block_size": 256,
    "n_embd": 384,
    "n_head": 6,
    "n_layer": 6,
    "ffwd_expansion": 4,
    "dropout": 0.2,
    "use_pos_emb": True,
    "use_attention": True,
    "use_ffwd": True,
    "use_residual": True,
    "use_layernorm": True,
}

TRAIN_CONFIG = TrainConfig(
    batch_size=64,
    max_iters=10000,
    learning_rate=3e-4,
    eval_interval=500,
    eval_iters=200,
)

# changes from the full model. run.py trains them in this order.
VARIANTS: dict[str, dict[str, Any]] = {
    "full": {},
    "no_pos_emb": {"use_pos_emb": False},
    "single_head": {"n_head": 1},
    "no_attention": {"use_attention": False},
    "no_ffwd": {"use_ffwd": False},
    "single_block": {"n_layer": 1},
    "no_residual": {"use_residual": False},
    "no_layernorm": {"use_layernorm": False},
    "no_dropout": {"dropout": 0.0},
    # reference point: token embedding and lm_head only
    "bigram": {
        "n_layer": 0,
        "use_pos_emb": False,
        "use_attention": False,
        "use_ffwd": False,
    },
}

# tiny settings to check on a laptop CPU that a variant runs at all
SMOKE_MODEL: dict[str, Any] = {
    "block_size": 32,
    "n_embd": 64,
    "n_head": 4,
    "n_layer": 2,
}
SMOKE_TRAIN = TrainConfig(
    batch_size=8,
    max_iters=50,
    learning_rate=1e-3,
    eval_interval=25,
    eval_iters=5,
)


def build_model_config(variant: str, vocab_size: int, smoke: bool) -> ModelConfig:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}. Known: {list(VARIANTS)}")
    settings = FULL_MODEL | (SMOKE_MODEL if smoke else {})
    config = ModelConfig(vocab_size=vocab_size, **settings)
    return replace(config, **VARIANTS[variant])


def build_train_config(smoke: bool) -> TrainConfig:
    return SMOKE_TRAIN if smoke else TRAIN_CONFIG
