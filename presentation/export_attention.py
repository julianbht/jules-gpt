"""Export attention weights and next-character predictions for the attention page.

Runs the trained full and no_attention models on one passage from the validation
split. Writes data/attention/attention.js, which presentation/attention.html loads.

Usage:
    uv run presentation/export_attention.py
"""

import base64
import json
import random
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gpt import GPT, AttentionHead, ModelConfig  # noqa: E402

RUNS_DIR = ROOT / "data" / "runs"
OUTPUT_DIR = ROOT / "data" / "attention"
PAGE_TEMPLATE = Path(__file__).resolve().parent / "attention.html"
# character offset of the passage in input.txt. it lies in the validation split.
PASSAGE_START = 1_003_899
PASSAGE_LENGTH = 217
TOP_K = 5
# random validation chunks to measure what each head attends to
STAT_CHUNKS = 40
STAT_SEED = 0


def load_model(variant: str) -> tuple[GPT, list[str]]:
    checkpoint = torch.load(RUNS_DIR / variant / "model.pt", map_location="cpu")
    model = GPT(config=ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint["vocab"]


def capture_attention(model: GPT) -> dict[tuple[int, int], torch.Tensor]:
    """Record the attention weights of every head on each forward pass.

    AttentionHead does not return its weights, so the hook computes them again
    from the head's input with the head's own key and query layers.
    """
    weights: dict[tuple[int, int], torch.Tensor] = {}

    def hook(layer: int, head: int):
        def record(module: AttentionHead, inputs: tuple[torch.Tensor], _output) -> None:
            x = inputs[0]
            T = x.shape[1]
            k = module.key(x)
            q = module.query(x)
            scores = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
            scores = scores.masked_fill(module.tril[:T, :T] == 0, float("-inf"))
            weights[(layer, head)] = F.softmax(scores, dim=-1)[0]

        return record

    for layer, block in enumerate(model.blocks):
        assert block.sa_heads is not None
        for head, module in enumerate(block.sa_heads.heads):
            module.register_forward_hook(hook(layer, head))
    return weights


def context_type(text: str, t: int) -> str:
    """Name the situation when the model predicts text[t + 1] from text[: t + 1]."""
    line = text[text.rfind("\n", 0, t + 1) + 1 : t + 1]
    if line and line.isupper() and not any(c in line for c in ".,;!?'"):
        return "inside a speaker name"
    if text[t] == "\n" and text[t - 1] == "\n":
        return "first letter of a speaker name"
    if text[t] == "\n":
        return "first character of a line"
    if text[t] == " ":
        return "first letter of a word"
    if text[t + 1] in " \n,.;:!?":
        return "end of a word"
    return "middle of a word"


def head_stats(
    model: GPT,
    weights: dict[tuple[int, int], torch.Tensor],
    encode,
    val_text: str,
) -> dict[str, dict[str, float]]:
    """Average share of attention on the previous character, the earlier letters
    of the current word and the start of the current line."""
    rng = random.Random(STAT_SEED)
    sums: dict[tuple[int, int], dict[str, float]] = {}
    counts = {"prev": 0, "word": 0, "line": 0}
    block = model.config.block_size
    for _ in range(STAT_CHUNKS):
        start = rng.randint(0, len(val_text) - block - 1)
        chunk = val_text[start : start + block]
        with torch.no_grad():
            model(torch.tensor([encode(chunk)]))
        for t in range(32, block):
            word_start = max(chunk.rfind(" ", 0, t + 1), chunk.rfind("\n", 0, t + 1)) + 1
            line_start = chunk.rfind("\n", 0, t)
            has_word = t - word_start >= 2
            counts["prev"] += 1
            counts["word"] += has_word
            counts["line"] += line_start >= 0
            for key, w in weights.items():
                s = sums.setdefault(key, {"prev": 0.0, "word": 0.0, "line": 0.0})
                s["prev"] += w[t, t - 1].item()
                if has_word:
                    # earlier letters only: the previous character has its own score
                    s["word"] += w[t, word_start : t - 1].sum().item()
                if line_start >= 0:
                    s["line"] += w[t, line_start].item()
    return {
        f"{layer},{head}": {name: round(s[name] / counts[name], 3) for name in s}
        for (layer, head), s in sorted(sums.items())
    }


def context_losses(
    full: GPT, no_attention: GPT, encode, val_text: str
) -> list[dict[str, float | str | int]]:
    """Mean loss of both models per context type over the validation split."""
    block = full.config.block_size
    totals: dict[str, list[float]] = {}
    with torch.no_grad():
        for start in range(0, len(val_text) - block - 1, block):
            chunk = val_text[start : start + block + 1]
            x = torch.tensor([encode(chunk[:-1])])
            y = torch.tensor(encode(chunk[1:]))
            loss_full = F.cross_entropy(full(x)[0][0], y, reduction="none")
            loss_none = F.cross_entropy(no_attention(x)[0][0], y, reduction="none")
            # skip the first positions, where both models see almost no context
            for t in range(16, block):
                total = totals.setdefault(context_type(chunk, t), [0.0, 0.0, 0])
                total[0] += loss_full[t].item()
                total[1] += loss_none[t].item()
                total[2] += 1
    rows = [
        {
            "context": name,
            "n": int(n),
            "full": round(a / n, 3),
            "no_attention": round(b / n, 3),
        }
        for name, (a, b, n) in totals.items()
    ]
    return sorted(rows, key=lambda r: r["full"] - r["no_attention"])


def top_predictions(logits: torch.Tensor, vocab: list[str]) -> list[list]:
    probs = F.softmax(logits, dim=-1)
    values, indices = probs.topk(TOP_K)
    return [[vocab[i], round(p, 4)] for p, i in zip(values.tolist(), indices.tolist())]


def main() -> None:
    text = (ROOT / "input.txt").read_text(encoding="utf-8")
    # same split as run.py
    split = int(0.9 * len(text))
    if PASSAGE_START < split:
        raise SystemExit("PASSAGE_START must lie in the validation split.")
    val_text = text[split:]
    # one character more than shown, so the last shown character has a true next one
    passage = text[PASSAGE_START : PASSAGE_START + PASSAGE_LENGTH + 1]

    full, vocab = load_model("full")
    no_attention, vocab_check = load_model("no_attention")
    if vocab != vocab_check:
        raise SystemExit("The full and no_attention runs use different vocabularies.")
    stoi = {c: i for i, c in enumerate(vocab)}

    def encode(s: str) -> list[int]:
        return [stoi[c] for c in s]

    weights = capture_attention(full)
    stats = head_stats(full, weights, encode, val_text)
    losses = context_losses(full, no_attention, encode, val_text)

    x = torch.tensor([encode(passage[:-1])])
    with torch.no_grad():
        logits_full = full(x)[0][0]
        logits_none = no_attention(x)[0][0]
    T = len(passage) - 1

    # lower triangle of every head, row after row, as bytes 0..255
    att = bytearray()
    for key in sorted(weights):
        w = weights[key]
        for t in range(T):
            att.extend(round(v * 255) for v in w[t, : t + 1].tolist())

    positions = []
    for t in range(T):
        target = stoi[passage[t + 1]]
        positions.append(
            {
                "full": top_predictions(logits_full[t], vocab),
                "none": top_predictions(logits_none[t], vocab),
                "p_full": round(F.softmax(logits_full[t], -1)[target].item(), 4),
                "p_none": round(F.softmax(logits_none[t], -1)[target].item(), 4),
            }
        )

    data = {
        "text": passage,
        "n_layer": full.config.n_layer,
        "n_head": full.config.n_head,
        "attention": base64.b64encode(bytes(att)).decode("ascii"),
        "positions": positions,
        "head_stats": stats,
        "context_losses": losses,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "attention.js").write_text(
        "window.ATTENTION = " + json.dumps(data, separators=(",", ":")) + ";\n"
    )
    (OUTPUT_DIR / "index.html").write_text(PAGE_TEMPLATE.read_text(encoding="utf-8"))
    print(
        f"Exported {T} characters, {len(weights)} heads and "
        f"{len(losses)} context types to {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
