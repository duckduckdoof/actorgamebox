#!/bin/bash

# Create a new job using command-line args.

SCRIPT="${1:-sgf}"

CUDA="${2:-0}"

GAME="${3:-Pong}"

CONFIG="${4:-base}"

DECODE="${5:-true}"

SEED="${6:-1}"

VERSION="${7:-v5}"

if [[ "${DECODE,,}" == "true" ]]; then
	python ${SCRIPT}.py \
		--device cuda:${CUDA} \
		--game ${GAME}NoFrameskip-v4 \
		--project sgf-mod-${VERSION} \
		--config configs/${CONFIG}.yaml \
		--amp \
		--compile \
		--save \
		--wm_eval decoder \
		--seed $SEED \
		--name $GAME.$SEED-$CONFIG \
		--group $GAME
else
	python ${SCRIPT}.py \
		--device cuda:${CUDA} \
		--game ${GAME}NoFrameskip-v4 \
		--project sgf-mod-${VERSION} \
		--config configs/${CONFIG}.yaml \
		--amp \
		--compile \
		--save \
		--seed $SEED \
		--name $GAME.$SEED-$CONFIG \
		--group $GAME
fi
