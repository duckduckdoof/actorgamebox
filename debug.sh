#!/bin/bash

# Create a new job using command-line args.

SCRIPT="${1:-sgf}"

CUDA="${2:-0}"

GAME="${3:-Pong}"

CONFIG="${4:-base}"

SEED="${5:-1}"

VERSION="${6:-v4}"

# Run in the foreground, for debugging.
python ${SCRIPT}.py \
        --device cuda:${CUDA} \
        --game ${GAME}NoFrameskip-v4 \
        --project sgf-mod-${VERSION} \
        --config configs/${CONFIG}.yaml \
        --amp \
        --compile \
        --seed $SEED \
        --name $GAME.$SEED-$CONFIG \
        --group debug \
        --debug
