"""Fetch fine-tuned checkpoints from the Hugging Face Hub into models/.

Weights are not committed: they are hundreds of megabytes and git is the wrong
tool for them. Publish a fine-tune to the Hub, point ``--repo`` at it, and the
workers pick it up from ``models/``.

Licence note worth repeating: ``microsoft/layoutlmv3-base`` is CC BY-NC-SA 4.0,
so anything derived from it is non-commercial. Donut's base is MIT.
"""

from __future__ import annotations

import argparse
from pathlib import Path

DEFAULTS = {
    "layoutlmv3": "HetanshiPoriya/layoutlmv3-invoiceiq",
    "donut": "HetanshiPoriya/donut-invoiceiq",
}
LOCAL_DIRS = {
    "layoutlmv3": "layoutlmv3-invoice",
    "donut": "donut-invoice",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=[*DEFAULTS, "all"])
    parser.add_argument("--repo", help="override the Hub repository id")
    parser.add_argument("--out", type=Path, default=Path("models"))
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - optional extra
        raise SystemExit("Needs huggingface_hub: pip install 'invoiceiq[ml]'") from exc

    targets = [*DEFAULTS] if args.model == "all" else [args.model]
    for name in targets:
        repo = args.repo or DEFAULTS[name]
        destination = args.out / LOCAL_DIRS[name]
        print(f"Downloading {repo} -> {destination}")
        try:
            snapshot_download(repo_id=repo, local_dir=str(destination))
        except Exception as exc:
            print(f"  failed: {exc}")
            print(
                f"  No published checkpoint yet? Train one with "
                f"training/train_{'layoutlm' if name == 'layoutlmv3' else 'donut'}.py, "
                f"or keep using the rules engine."
            )
            continue
        print(f"  done: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
