#!/bin/bash

# Get 30k / 60k checkpoints for a target run.

RUN_ID="$1"

python pull_run.py $RUN_ID --step 30000
python pull_run.py $RUN_ID --step 60000
