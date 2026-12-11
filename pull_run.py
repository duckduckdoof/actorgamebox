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
    args = parser.parse_args()

    api = wandb.Api()
    run = api.run(args.run_path)

    config = dict(run.config)
    summary = dict(run.summary._json_dict)
    history_df = pd.DataFrame(run.scan_history())

    with open(f"{run.id}_config.json", "w") as f:
        json.dump(config, f, indent=2)

    with open(f"{run.id}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    history_df.to_csv(f"{run.id}_history.csv", index=False)

    print(
        f"Saved {len(history_df)} rows and {len(history_df.columns)} columns "
        f"for run '{run.name}'."
    )


if __name__ == "__main__":
    main()