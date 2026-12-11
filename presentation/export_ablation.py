"""Export the leave-one-out results for the ablation page.

Reads <runs_dir>/<variant>/metrics.json for every variant in variants.py.
Writes data/ablation/ablation.js and data/ablation/index.html, a copy of
presentation/ablation.html. Variants without results yet are left out.

Usage:
    uv run presentation/export_ablation.py [runs_dir]

runs_dir defaults to data/runs-bpe.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from variants import VARIANTS  # noqa: E402

DEFAULT_RUNS_DIR = ROOT / "data" / "runs-bpe"
OUTPUT_DIR = ROOT / "data" / "ablation"
PAGE_TEMPLATE = Path(__file__).resolve().parent / "ablation.html"


def main() -> None:
    runs_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RUNS_DIR
    variants = []
    missing = []
    for name in VARIANTS:
        path = runs_dir / name / "metrics.json"
        if not path.exists():
            missing.append(name)
            continue
        metrics = json.loads(path.read_text(encoding="utf-8"))
        best = min(metrics["loss_history"], key=lambda entry: entry["val"])
        variants.append(
            {
                "key": name,
                "n_params": metrics["n_params"],
                "val_loss": round(best["val"], 4),
                "best_step": best["step"],
                "sample": metrics["sample"],
            }
        )
    if not variants or variants[0]["key"] != "full":
        raise SystemExit(f"{runs_dir} has no results for the full model.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = {"runs_dir": runs_dir.name, "variants": variants}
    (OUTPUT_DIR / "ablation.js").write_text(
        "window.ABLATION = " + json.dumps(data, ensure_ascii=False) + ";\n",
        encoding="utf-8",
    )
    (OUTPUT_DIR / "index.html").write_text(
        PAGE_TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8"
    )
    print(
        f"Exported {len(variants)} variants from {runs_dir} to {OUTPUT_DIR}"
        + (f", missing {missing}" if missing else "")
    )


if __name__ == "__main__":
    main()
