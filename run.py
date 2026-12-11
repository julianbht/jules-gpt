"""Train ablation variants one after another and save their results.

Usage:
    uv run run.py [variant ...] [--smoke]

Without variant names, it trains all variants in the order of variants.py.
A variant whose metrics.json already exists is skipped,
so a restarted run continues where it stopped.

Reads the tokenizer and tokens that prepare_data.py wrote to DATA_DIR
(defaults to data/tinystories). Run that first.

Writes to OUTPUT_DIR (defaults to data/runs):
    <variant>/metrics.json  configs, parameter count, loss history, generated sample
    <variant>/model.pt      model config, tokenizer and the weights with the best val loss

Loss is in nats per token. bits per character (bpc) divides out the token length,
so runs with different tokenizers can be compared.
The sample starts at the end-of-text token, so the model writes a new story.

Set REQUIRE_CUDA=1 to stop when no GPU is found, instead of training on the CPU.
"""

import argparse
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from gpt import GPT, device, train
from tokenizer import BPETokenizer
from variants import VARIANTS, build_model_config, build_train_config

TRAIN_SEED = 1337
SAMPLE_SEED = 42
SAMPLE_LENGTH = 200  # in tokens


def run_variant(
    variant: str,
    tokenizer: BPETokenizer,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    val_chars_per_token: float,
    start_token: int,
    output_dir: Path,
    smoke: bool,
) -> dict[str, float]:
    """Train one variant, save its results and return its best val loss and bpc."""
    model_config = build_model_config(
        variant=variant, vocab_size=tokenizer.vocab_size, smoke=smoke
    )
    train_config = build_train_config(smoke=smoke)
    print(f"\n=== Variant: {variant} ===")
    print(model_config)
    print(train_config)

    # same seed for every variant, so they start from the same random state
    torch.manual_seed(seed=TRAIN_SEED)
    model = GPT(config=model_config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:_}")

    optimizer = torch.optim.AdamW(
        params=model.parameters(), lr=train_config.learning_rate
    )
    start_time = time.perf_counter()
    history = train(
        train_data=train_data,
        val_data=val_data,
        model=model,
        optimizer=optimizer,
        config=train_config,
        block_size=model_config.block_size,
    )
    train_seconds = time.perf_counter() - start_time
    # train() leaves the model at the evaluation with the lowest val loss
    best = min(history, key=lambda entry: entry["val"])
    best_val_bpc = best["val"] / math.log(2) / val_chars_per_token

    torch.manual_seed(seed=SAMPLE_SEED)
    model.eval()
    start = torch.tensor(data=[[start_token]], dtype=torch.long, device=device)
    generated = model.generate(idcs=start, max_new_tokens=SAMPLE_LENGTH)[0].tolist()
    sample = tokenizer.decode(generated[1:])

    output_dir.mkdir(parents=True, exist_ok=True)
    # state_dict holds every parameter and buffer by name.
    # the config is needed to rebuild the same architecture before loading it.
    torch.save(
        obj={
            "model_config": asdict(model_config),
            "tokenizer": tokenizer.to_json(),
            "state_dict": model.state_dict(),
        },
        f=output_dir / "model.pt",
    )
    # written last: its presence marks the variant as done
    metrics = {
        "variant": variant,
        "smoke": smoke,
        "device": device,
        "torch_version": torch.__version__,
        "model_config": asdict(model_config),
        "train_config": asdict(train_config),
        "n_params": n_params,
        "train_seconds": round(train_seconds, 1),
        "loss_history": history,
        "final_train_loss": history[-1]["train"],
        "final_val_loss": history[-1]["val"],
        "best_step": best["step"],
        "best_val_loss": best["val"],
        "val_chars_per_token": val_chars_per_token,
        "best_val_bpc": best_val_bpc,
        "sample": sample,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"Sample:\n{sample}")
    print(
        f"Done: {variant} in {train_seconds / 60:.1f} min, best val loss "
        f"{best['val']:.4f} ({best_val_bpc:.3f} bpc) at step {best['step']}, "
        f"results in {output_dir}"
    )
    return {"val": best["val"], "bpc": best_val_bpc}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("variants", nargs="*", help=f"any of {list(VARIANTS)}")
    parser.add_argument("--smoke", action="store_true", help="tiny model and run")
    args = parser.parse_args()

    if os.environ.get("REQUIRE_CUDA") == "1" and device != "cuda":
        raise SystemExit("REQUIRE_CUDA=1 but torch finds no GPU.")
    print(f"Device: {device}, torch {torch.__version__}")

    variants: list[str] = args.variants or list(VARIANTS)
    # check names before training, not hours later when the variant comes up
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        raise SystemExit(f"Unknown variants {unknown}. Known: {list(VARIANTS)}")
    output_root = Path(os.environ.get("OUTPUT_DIR", "data/runs"))

    data_dir = Path(os.environ.get("DATA_DIR", "data/tinystories"))
    meta_path = data_dir / "meta.json"
    if not meta_path.exists():
        raise SystemExit(f"{meta_path} not found. Run prepare_data.py first.")
    meta = json.loads(meta_path.read_text())
    tokenizer = BPETokenizer.from_json((data_dir / "tokenizer.json").read_text())

    def load_tokens(name: str, expected: int) -> torch.Tensor:
        tokens = np.fromfile(data_dir / name, dtype=np.uint16)
        if len(tokens) != expected:
            raise SystemExit(f"{name} has {len(tokens)} tokens, meta.json says {expected}.")
        return torch.from_numpy(tokens.astype(np.int64)).to(device)

    train_data = load_tokens("train.bin", meta["train_tokens"])
    val_data = load_tokens("val.bin", meta["val_tokens"])
    val_chars_per_token = meta["val_chars"] / meta["val_tokens"]
    print(
        f"Tokenizer: {tokenizer.vocab_size} tokens, {len(train_data):_} train and "
        f"{len(val_data):_} val tokens, {val_chars_per_token:.2f} chars per val token"
    )

    results: dict[str, dict[str, float]] = {}
    skipped: list[str] = []
    for variant in variants:
        output_dir = output_root / variant
        if (output_dir / "metrics.json").exists():
            print(f"Skipping {variant}: {output_dir / 'metrics.json'} exists.")
            skipped.append(variant)
            continue
        results[variant] = run_variant(
            variant=variant,
            tokenizer=tokenizer,
            train_data=train_data,
            val_data=val_data,
            val_chars_per_token=val_chars_per_token,
            start_token=tokenizer.token_id(meta["end_of_text"]),
            output_dir=output_dir,
            smoke=args.smoke,
        )

    print("\n=== Summary: best val loss ===")
    for variant, result in results.items():
        print(f"  {variant:<14} {result['val']:.4f}  {result['bpc']:.3f} bpc")
    print(
        f"Trained {len(results)} variants, skipped {len(skipped)} "
        f"(already done), results in {output_root}"
    )


if __name__ == "__main__":
    main()
