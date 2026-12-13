"""Export attention weights and next-token predictions for the attention page.

For every run in RUNS, runs its full and no_attention models on one passage
from the validation text, measures what each head looks at on average, and
compares the loss of both models by what they have to predict next.
Writes data/attention/attention.js and data/attention/index.html, a copy of
presentation/attention.html. A run folder that does not exist is left out.

Usage:
    uv run presentation/export_attention.py
"""

import base64
import json
import random
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gpt import GPT, AttentionHead, ModelConfig  # noqa: E402
from prepare_data import END_OF_TEXT, stories  # noqa: E402
from tokenizer import BPETokenizer  # noqa: E402


@dataclass(frozen=True)
class Run:
    folder: str  # in data/
    name: str  # on the page
    source: str  # "tinystories" or "shakespeare"


# the first one opens first
RUNS = [
    Run(folder="runs-tinystories", name="TinyStories", source="tinystories"),
    Run(folder="runs-bpe", name="Shakespeare, word pieces", source="shakespeare"),
    Run(folder="runs", name="Shakespeare, characters", source="shakespeare"),
]
OUTPUT_DIR = ROOT / "data" / "attention"
PAGE_TEMPLATE = Path(__file__).resolve().parent / "attention.html"

SHAKESPEARE_TEXT = ROOT / "input.txt"
# character offset of the passage in input.txt. it lies in the validation split.
SHAKESPEARE_PASSAGE_START = 1_003_899
# the whole TinyStories validation file, as prepare_data.py downloads it
TINYSTORIES_VAL = ROOT / "data" / "tinystories-sample" / "val.txt"
# a validation story where two names come back several times
TINYSTORIES_PASSAGE_STORY = 9
PASSAGE_LENGTH = 217  # tokens shown, at most

TOP_K = 5
# random validation chunks to measure what each head attends to
STAT_CHUNKS = 40
STAT_SEED = 0
STAT_SKIP = 32  # the first positions of a chunk have little to look back at
# validation tokens for the loss by context, and how many windows run at once
LOSS_TOKENS = 250_000
LOSS_BATCH = 32
LOSS_SKIP = 16  # positions where both models see almost no context


@dataclass(frozen=True)
class Units:
    """What the model reads: characters or tokens, and their text."""

    kind: str  # "character" or "token"
    pieces: list[str]  # the text of every id
    end_of_text: int | None  # the id of the marker between stories, if any
    encode_texts: Callable[[list[str]], list[list[int]]]


def load_model(run_dir: Path, variant: str) -> tuple[GPT, dict]:
    checkpoint = torch.load(run_dir / variant / "model.pt", map_location="cpu")
    model = GPT(config=ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def load_units(checkpoint: dict) -> Units:
    if "vocab" in checkpoint:
        vocab: list[str] = checkpoint["vocab"]
        stoi = {c: i for i, c in enumerate(vocab)}
        return Units(
            kind="character",
            pieces=vocab,
            end_of_text=None,
            encode_texts=lambda texts: [[stoi[c] for c in t] for t in texts],
        )
    tokenizer = BPETokenizer.from_json(checkpoint["tokenizer"])
    pieces = [tokenizer.decode([i]) for i in range(tokenizer.vocab_size)]
    end_of_text = tokenizer.tokenizer.token_to_id(END_OF_TEXT)
    return Units(
        kind="token",
        pieces=pieces,
        end_of_text=end_of_text,
        encode_texts=tokenizer.encode_batch,
    )


def load_text(run: Run, units: Units) -> tuple[list[int], list[int]]:
    """Return the passage and the first LOSS_TOKENS validation tokens."""
    if run.source == "shakespeare":
        text = SHAKESPEARE_TEXT.read_text(encoding="utf-8")
        # same split as run.py
        split = int(0.9 * len(text))
        if SHAKESPEARE_PASSAGE_START < split:
            raise SystemExit("SHAKESPEARE_PASSAGE_START must lie in the validation split.")
        # enough characters for PASSAGE_LENGTH tokens, plus the next one
        start = SHAKESPEARE_PASSAGE_START
        passage_text = text[start : start + 8 * (PASSAGE_LENGTH + 1)]
        passage = units.encode_texts([passage_text])[0][: PASSAGE_LENGTH + 1]
        val = units.encode_texts([text[split:]])[0][:LOSS_TOKENS]
        return passage, val

    if not TINYSTORIES_VAL.exists():
        raise SystemExit(f"{TINYSTORIES_VAL} not found. It is the TinyStories V2 validation file.")
    if units.end_of_text is None:
        raise SystemExit(f"The {run.folder} tokenizer has no {END_OF_TEXT!r} token.")
    end = units.end_of_text
    val_stories = list(stories(TINYSTORIES_VAL.read_text(encoding="utf-8")))
    encoded = units.encode_texts(val_stories)
    # like the training data: each story follows an end-of-text marker
    passage = [end, *encoded[TINYSTORIES_PASSAGE_STORY], end][: PASSAGE_LENGTH + 1]
    val: list[int] = []
    for story in encoded:
        if len(val) >= LOSS_TOKENS:
            break
        val.extend([*story, end])
    return passage, val[:LOSS_TOKENS]


class AttentionRecorder:
    """Record the attention weights of every head on each forward pass.

    AttentionHead does not return its weights, so the hook computes them again
    from the head's input with the head's own key and query layers.
    """

    def __init__(self, model: GPT) -> None:
        self.weights: dict[tuple[int, int], torch.Tensor] = {}
        for layer, block in enumerate(model.blocks):
            assert block.sa_heads is not None
            for head, module in enumerate(block.sa_heads.heads):
                module.register_forward_hook(self.hook(layer, head))

    def hook(self, layer: int, head: int):
        def record(module: AttentionHead, inputs: tuple[torch.Tensor], _output) -> None:
            x = inputs[0]
            T = x.shape[1]
            scores = module.query(x) @ module.key(x).transpose(-2, -1)
            scores = scores * module.key.out_features**-0.5
            scores = scores.masked_fill(module.tril[:T, :T] == 0, float("-inf"))
            self.weights[(layer, head)] = F.softmax(scores, dim=-1)[0]

        return record

    def stacked(self) -> np.ndarray:
        """All heads as one array: (head, T, T), heads in layer order."""
        return torch.stack([self.weights[k] for k in sorted(self.weights)]).numpy()


def word_start(pieces: list[str], t: int) -> int:
    """The position where the word at position t begins.

    A piece of only whitespace ends the word before it. A piece that starts
    with a space begins a new word. Works for characters and for tokens.
    """
    for j in range(t, -1, -1):
        piece = pieces[j]
        if not piece.strip():
            return j + 1
        if piece.startswith(" "):
            return j
    return 0


def head_stats(
    model: GPT, recorder: AttentionRecorder, val: list[int], units: Units
) -> dict[str, dict[str, float]]:
    """Average share of attention on seven places, per head:
    prev   the previous position
    word   the earlier pieces of the current word, without the previous one
    line   the line break that starts the current line
    first  the first position of the chunk
    story  the end-of-text marker that starts the current story
    same   earlier positions with the same token
    copy   the positions right after an earlier copy of the current token
    """
    names = ["prev", "word", "line", "first", "story", "same", "copy"]
    rng = random.Random(STAT_SEED)
    block = model.config.block_size
    sums: dict[str, np.ndarray] = {}
    counts = dict.fromkeys(names, 0)
    for _ in range(STAT_CHUNKS):
        start = rng.randint(0, len(val) - block - 1)
        ids = val[start : start + block]
        pieces = [units.pieces[i] for i in ids]
        with torch.no_grad():
            model(torch.tensor([ids]))
        w = recorder.stacked()  # (head, T, T)
        for name in names:
            sums.setdefault(name, np.zeros(w.shape[0]))
        for t in range(STAT_SKIP, block):
            places = {"prev": [t - 1], "first": [0]}
            begin = word_start(pieces, t)
            if t - begin >= 2:
                places["word"] = list(range(begin, t - 1))
            line = next((j for j in range(t - 1, -1, -1) if "\n" in pieces[j]), None)
            if line is not None:
                places["line"] = [line]
            story = next((j for j in range(t - 1, -1, -1) if ids[j] == units.end_of_text), None)
            if story is not None:
                places["story"] = [story]
            same = [i for i in range(t - 1) if ids[i] == ids[t]]
            if same:
                places["same"] = same
            # the previous position already has its own score
            copy = [i + 1 for i in same if i + 1 < t - 1]
            if copy:
                places["copy"] = copy
            for name, where in places.items():
                sums[name] += w[:, t, where].sum(axis=-1)
                counts[name] += 1
    keys = [f"{layer},{head}" for layer, head in sorted(recorder.weights)]
    return {
        key: {name: round(float(sums[name][k] / max(counts[name], 1)), 3) for name in names}
        for k, key in enumerate(keys)
    }


def character_context(text: str, t: int) -> str:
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


def token_context(pieces: list[str], ids: list[int], t: int, units: Units, seen: set[str]) -> str:
    """Name the situation when the model predicts ids[t + 1].
    seen holds the words of ids[: t + 1]."""
    target = ids[t + 1]
    piece = units.pieces[target]
    word = piece.strip()
    if target == units.end_of_text:
        return "end of the story"
    if "\n" in piece:
        return "line break"
    if word and not any(c.isalnum() for c in word):
        return "punctuation"
    if not piece.startswith(" ") and pieces[t][-1:].isalnum():
        return "rest of a word"
    if len(word) <= 3:
        return "short word"
    # longer words carry the content: names, things, places
    return "longer word, already in the text" if word in seen else "longer word, new"


def context_losses(
    full: GPT, no_attention: GPT, val: list[int], units: Units
) -> list[dict[str, float | str | int]]:
    """Mean loss of both models per context type over the validation tokens."""
    block = full.config.block_size
    starts = list(range(0, len(val) - block - 1, block))
    totals: dict[str, list[float]] = {}
    for b in range(0, len(starts), LOSS_BATCH):
        windows = [val[s : s + block + 1] for s in starts[b : b + LOSS_BATCH]]
        x = torch.tensor([w[:-1] for w in windows])
        y = torch.tensor([w[1:] for w in windows])
        with torch.no_grad():
            loss_full = F.cross_entropy(full(x)[0].transpose(1, 2), y, reduction="none")
            loss_none = F.cross_entropy(no_attention(x)[0].transpose(1, 2), y, reduction="none")
        for row, ids in enumerate(windows):
            pieces = [units.pieces[i] for i in ids]
            text = "".join(pieces)
            seen: set[str] = set()
            for t in range(block):
                # words of an earlier story do not count as already in the text
                if ids[t] == units.end_of_text:
                    seen.clear()
                else:
                    seen.add(pieces[t].strip())
                if t < LOSS_SKIP:
                    continue
                if units.kind == "character":
                    name = character_context(text, t)
                else:
                    name = token_context(pieces, ids, t, units, seen)
                total = totals.setdefault(name, [0.0, 0.0, 0])
                total[0] += loss_full[row, t].item()
                total[1] += loss_none[row, t].item()
                total[2] += 1
    rows = [
        {"context": name, "n": int(n), "full": round(a / n, 3), "no_attention": round(c / n, 3)}
        for name, (a, c, n) in totals.items()
    ]
    return sorted(rows, key=lambda r: r["full"] - r["no_attention"])


def top_predictions(logits: torch.Tensor, units: Units) -> list[list]:
    probs = F.softmax(logits, dim=-1)
    values, indices = probs.topk(TOP_K)
    return [[units.pieces[i], round(p, 4)] for p, i in zip(values.tolist(), indices.tolist())]


def export_run(run: Run) -> dict | None:
    run_dir = ROOT / "data" / run.folder
    if not run_dir.exists():
        print(f"Skipping {run.name}: {run_dir} does not exist.")
        return None
    print(f"{run.name}:")
    full, checkpoint = load_model(run_dir, "full")
    no_attention, checkpoint_none = load_model(run_dir, "no_attention")
    units = load_units(checkpoint)
    if load_units(checkpoint_none).pieces != units.pieces:
        raise SystemExit(f"{run.folder}: full and no_attention use different vocabularies.")
    passage, val = load_text(run, units)

    recorder = AttentionRecorder(full)
    stats = head_stats(full, recorder, val, units)
    print("  head stats done")
    losses = context_losses(full, no_attention, val, units)
    print("  context losses done")

    x = torch.tensor([passage[:-1]])
    with torch.no_grad():
        logits_full = full(x)[0][0]
        logits_none = no_attention(x)[0][0]
    T = len(passage) - 1

    # lower triangle of every head, row after row, as bytes 0..255
    att = bytearray()
    for key in sorted(recorder.weights):
        w = recorder.weights[key]
        for t in range(T):
            att.extend(round(v * 255) for v in w[t, : t + 1].tolist())

    positions = []
    for t in range(T):
        target = passage[t + 1]
        positions.append(
            {
                "full": top_predictions(logits_full[t], units),
                "none": top_predictions(logits_none[t], units),
                "p_full": round(F.softmax(logits_full[t], -1)[target].item(), 4),
                "p_none": round(F.softmax(logits_none[t], -1)[target].item(), 4),
            }
        )
    print(f"  {T} {units.kind}s in the passage, {len(stats)} heads, {len(losses)} context types")
    return {
        "name": run.name,
        "unit": units.kind,
        "tokens": [units.pieces[i] for i in passage],
        "end_of_text": units.pieces[units.end_of_text] if units.end_of_text is not None else None,
        "n_layer": full.config.n_layer,
        "n_head": full.config.n_head,
        "attention": base64.b64encode(bytes(att)).decode("ascii"),
        "positions": positions,
        "head_stats": stats,
        "context_losses": losses,
    }


def main() -> None:
    runs = [export_run(run) for run in RUNS]
    runs = [run for run in runs if run is not None]
    if not runs:
        raise SystemExit("No run folder found in data/.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "attention.js").write_text(
        "window.ATTENTION = " + json.dumps({"runs": runs}, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    (OUTPUT_DIR / "index.html").write_text(
        PAGE_TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8"
    )
    print(f"Exported {len(runs)} runs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
