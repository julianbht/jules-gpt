"""Export the leave-one-out results for the ablation page.

Reads <run>/<variant>/metrics.json for every run in RUNS and every variant
in variants.py. Writes data/ablation/ablation.js and data/ablation/index.html,
a copy of presentation/ablation.html. A run folder that does not exist is
left out, and so is a variant without results yet.

Usage:
    uv run presentation/export_ablation.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from variants import VARIANTS  # noqa: E402

# run folder in data/ and its name on the page. the first one opens first.
RUNS = [
    ("runs-tinystories", "TinyStories"),
    ("runs-bpe", "Shakespeare, word pieces"),
    ("runs", "Shakespeare, characters"),
]
OUTPUT_DIR = ROOT / "data" / "ablation"
PAGE_TEMPLATE = Path(__file__).resolve().parent / "ablation.html"
# the marker between two stories. a sample ends at the first one,
# so the page shows one story.
END_OF_TEXT = "<|endoftext|>"


def export_run(runs_dir: Path, name: str) -> dict | None:
    """The variants of one run, or None if the run folder does not exist."""
    if not runs_dir.exists():
        print(f"Skipping {name}: {runs_dir} does not exist.")
        return None
    variants = []
    missing = []
    for key in VARIANTS:
        path = runs_dir / key / "metrics.json"
        if not path.exists():
            missing.append(key)
            continue
        metrics = json.loads(path.read_text(encoding="utf-8"))
        best = min(metrics["loss_history"], key=lambda entry: entry["val"])
        variants.append(
            {
                "key": key,
                "n_params": metrics["n_params"],
                "val_loss": round(best["val"], 4),
                "best_step": best["step"],
                "sample": metrics["sample"].split(END_OF_TEXT)[0].strip("\n"),
            }
        )
    if not variants or variants[0]["key"] != "full":
        raise SystemExit(f"{runs_dir} has no results for the full model.")
    print(
        f"  {name}: {len(variants)} variants"
        + (f", missing {missing}" if missing else "")
    )
    return {"name": name, "variants": variants}


def main() -> None:
    runs = [export_run(ROOT / "data" / folder, name) for folder, name in RUNS]
    runs = [run for run in runs if run is not None]
    if not runs:
        raise SystemExit("No run folder found in data/.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "ablation.js").write_text(
        "window.ABLATION = " + json.dumps({"runs": runs}, ensure_ascii=False) + ";\n",
        encoding="utf-8",
    )
    (OUTPUT_DIR / "index.html").write_text(
        PAGE_TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8"
    )
    print(f"Exported {len(runs)} runs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
