"""Download a slice of TinyStories, train the BPE tokenizer and tokenize the data.

Usage:
    uv run prepare_data.py

Writes to DATA_DIR (defaults to data/tinystories):
    train.txt, val.txt  the raw text. A step is skipped if its output exists.
    tokenizer.json      the BPE tokenizer, trained on train.txt
    train.bin, val.bin  the tokens as uint16, one story after another,
                        each story followed by the end-of-text token
    meta.json           token and character counts

The train text is the first TRAIN_BYTES of the TinyStories V2 train file.
The val text is the whole TinyStories V2 validation file.
"""

import json
import os
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from tokenizer import BPETokenizer

DATASET_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main"
TRAIN_FILE = "TinyStoriesV2-GPT4-train.txt"
VAL_FILE = "TinyStoriesV2-GPT4-valid.txt"
TRAIN_BYTES = 700_000_000
VOCAB_SIZE = 4096
END_OF_TEXT = "<|endoftext|>"  # the marker between two stories in TinyStories
ENCODE_CHUNK = 10_000  # stories per encode call, to keep the memory use flat


def download(url: str, path: Path, max_bytes: int | None) -> None:
    """Download url to path, stopping after max_bytes. The text is cut after
    the last complete story, so no story is cut in half."""
    print(f"Downloading {url}")
    data = bytearray()
    with urllib.request.urlopen(url) as response:
        while max_bytes is None or len(data) < max_bytes:
            block = response.read(1 << 20)
            if not block:
                break
            data.extend(block)
    text = data.decode("utf-8", errors="ignore")
    last_end = text.rfind(END_OF_TEXT)
    if last_end < 0:
        raise SystemExit(f"{url} has no {END_OF_TEXT!r} markers between stories.")
    text = text[: last_end + len(END_OF_TEXT)] + "\n"
    path.write_text(text, encoding="utf-8")
    print(f"  wrote {len(text):_} characters to {path}")


def stories(text: str) -> Iterator[str]:
    """The stories of a TinyStories text, without the markers around them."""
    for story in text.split(END_OF_TEXT):
        story = story.strip()
        if story:
            yield story


def write_tokens(tokenizer: BPETokenizer, text: str, path: Path) -> int:
    """Write every story followed by the end-of-text token. Return the token count."""
    end_id = tokenizer.token_id(END_OF_TEXT)
    all_stories = list(stories(text))
    n_tokens = 0
    with path.open("wb") as f:
        for start in range(0, len(all_stories), ENCODE_CHUNK):
            chunk = all_stories[start : start + ENCODE_CHUNK]
            ids = [i for story in tokenizer.encode_batch(chunk) for i in [*story, end_id]]
            np.array(ids, dtype=np.uint16).tofile(f)
            n_tokens += len(ids)
    print(f"  wrote {n_tokens:_} tokens of {len(all_stories):_} stories to {path}")
    return n_tokens


def main() -> None:
    data_dir = Path(os.environ.get("DATA_DIR", "data/tinystories"))
    data_dir.mkdir(parents=True, exist_ok=True)
    if VOCAB_SIZE > np.iinfo(np.uint16).max + 1:
        raise SystemExit("The tokens are stored as uint16, so VOCAB_SIZE must be at most 65536.")

    train_txt, val_txt = data_dir / "train.txt", data_dir / "val.txt"
    if not train_txt.exists():
        download(f"{DATASET_URL}/{TRAIN_FILE}", train_txt, max_bytes=TRAIN_BYTES)
    if not val_txt.exists():
        download(f"{DATASET_URL}/{VAL_FILE}", val_txt, max_bytes=None)

    if (data_dir / "meta.json").exists():
        print(f"Skipping tokenization: {data_dir / 'meta.json'} exists.")
        return

    train_text = train_txt.read_text(encoding="utf-8")
    val_text = val_txt.read_text(encoding="utf-8")
    print(f"Training the tokenizer with {VOCAB_SIZE} tokens")
    tokenizer = BPETokenizer.train(
        texts=stories(train_text), vocab_size=VOCAB_SIZE, special_tokens=[END_OF_TEXT]
    )
    (data_dir / "tokenizer.json").write_text(tokenizer.to_json())

    print("Tokenizing")
    train_tokens = write_tokens(tokenizer, train_text, data_dir / "train.bin")
    val_tokens = write_tokens(tokenizer, val_text, data_dir / "val.bin")
    # the characters the val tokens stand for, without the markers
    val_chars = sum(len(story) for story in stories(val_text))
    # written last: its presence marks the data as ready
    meta = {
        "vocab_size": tokenizer.vocab_size,
        "end_of_text": END_OF_TEXT,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "val_chars": val_chars,
    }
    (data_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(
        f"Prepared {train_tokens:_} train and {val_tokens:_} val tokens "
        f"in {data_dir}"
    )


if __name__ == "__main__":
    main()
