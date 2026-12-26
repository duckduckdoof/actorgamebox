"""
pull_chkpt.py

Download wm.pt, agent.pt, and log_alpha_e.pt from a Weights & Biases run.
"""

from argparse import ArgumentParser
from pathlib import Path

import wandb

DEFAULT_FILES = ["wm.pt", "agent.pt", "log_alpha_e.pt"]


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("run_id", type=str, help="W&B run ID (e.g., hnkjlg40)")
    parser.add_argument("--project", type=str, required=True, help="W&B project name")
    parser.add_argument("--entity", type=str, default=None, help="W&B entity (defaults to logged-in user)")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory (defaults to checkpoints/<run_id>)")
    parser.add_argument("--include_decoder", action="store_true", help="Also download decoder.pt if present")
    parser.add_argument("--replace", action="store_true", help="Overwrite existing local files")
    args = parser.parse_args()

    api = wandb.Api()
    entity = args.entity or api.default_entity
    run_path = f"{entity}/{args.project}/{args.run_id}"
    run = api.run(run_path)

    out_dir = Path(args.out_dir) if args.out_dir else Path("checkpoints") / f"{run.name}_{args.run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = list(DEFAULT_FILES)
    if args.include_decoder:
        targets.append("decoder.pt")

    available = {f.name: f for f in run.files()}

    print(f"Run: {run.name} ({run_path})")
    print(f"Saving to: {out_dir}")

    for fname in targets:
        if fname not in available:
            print(f"  [MISSING] {fname} not found on run")
            continue

        file_obj = available[fname]
        size_mb = file_obj.size / (1024 * 1024)
        print(f"  [PULL] {fname} ({size_mb:.2f} MB)...")
        handle = file_obj.download(root=str(out_dir), replace=args.replace, exist_ok=True)
        if handle is not None:
            handle.close()

    print("Done.")


if __name__ == "__main__":
    main()