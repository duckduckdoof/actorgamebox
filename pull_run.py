# Quick script for retrieving wandb run info
import argparse
import json

import pandas as pd

import wandb


def main():
    parser = argparse.ArgumentParser(description="Download WandB run data.")
    parser.add_argument(
        "run_path",
        help="WandB run path in the format '<entity>/<project>/<run_id>'.",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=None,
        help="Save history only at this specific iteration/step.",
    )
    parser.add_argument(
        "--step-key",
        default="_step",
        help="Logged metric name for the iteration axis (default: '_step').",
    )
    args = parser.parse_args()

    api = wandb.Api()
    run = api.run(args.run_path)

    config = dict(run.config)
    summary = dict(run.summary._json_dict)

    if args.step is not None and args.step_key == "_step":
        # Fetch only the target step from the server
        rows = run.scan_history(min_step=args.step, max_step=args.step + 1)
        history = [r for r in rows if r.get("_step") == args.step]
    elif args.step is not None:
        rows = run.scan_history()
        history = [r for r in rows if r.get(args.step_key) == args.step]
    else:
        history = list(run.scan_history())

    history_df = pd.DataFrame(history)
    suffix = f"_step{args.step}" if args.step is not None else ""
    csv_path = f"tmp/{run.id}_history{suffix}.csv"

    with open(f"tmp/{run.id}_config.json", "w") as f:
        json.dump(config, f, indent=2)

    with open(f"tmp/{run.id}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    history_df.to_csv(csv_path, index=False)

    if history_df.empty and args.step is not None:
        print(
            f"No rows found where {args.step_key} == {args.step} "
            f"for run '{run.name}'."
        )
    else:
        print(
            f"Saved {len(history_df)} rows and {len(history_df.columns)} columns "
            f"to {csv_path} for run '{run.name}'."
        )

if __name__ == "__main__":
    main()