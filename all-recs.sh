#!/bin/bash

# PONG
python eval.py --device cuda:0 --config configs/default.yaml --compile --dir models/pong/default/ --record
python eval.py --device cuda:0 --config configs/base.yaml --compile --dir models/pong/default/ --record
# python eval.py --device cuda:0 --config configs/sacc.yaml --compile --dir models/pong/sacc/ --record
# python eval.py --device cuda:0 --config configs/sacc-coord.yaml --compile --dir models/pong/sacc-coord/ --record
# python eval.py --device cuda:0 --config configs/sacc-multi.yaml --compile --dir models/pong/sacc-multi/ --record
# python eval.py --device cuda:0 --config configs/sacc-multi-coord.yaml --compile --dir models/pong/sacc-multi-coord/ --record

# BREAKOUT
python eval.py --device cuda:0 --config configs/default.yaml --compile --dir models/breakout/default/ --record
python eval.py --device cuda:0 --config configs/base.yaml --compile --dir models/breakout/base/ --record
# python eval.py --device cuda:0 --game BreakoutNoFrameskip-v4 --config configs/sacc.yaml --compile --dir models/breakout/sacc/ --record
# python eval.py --device cuda:0 --game BreakoutNoFrameskip-v4 --config configs/sacc-coord.yaml --compile --dir models/breakout/sacc-coord/ --record
# python eval.py --device cuda:0 --game BreakoutNoFrameskip-v4 --config configs/sacc-multi.yaml --compile --dir models/breakout/sacc-multi/ --record
# python eval.py --device cuda:0 --game BreakoutNoFrameskip-v4 --config configs/sacc-multi-coord.yaml --compile --dir models/breakout/sacc-multi-coord/ --record

# BOXING
python eval.py --device cuda:0 --config configs/default.yaml --compile --dir models/boxing/default/ --record
python eval.py --device cuda:0 --config configs/base.yaml --compile --dir models/boxing/base/ --record
# python eval.py --device cuda:0 --game BoxingNoFrameskip-v4 --config configs/sacc.yaml --compile --dir models/boxing/sacc/ --record
# python eval.py --device cuda:0 --game BoxingNoFrameskip-v4 --config configs/sacc-coord.yaml --compile --dir models/boxing/sacc-coord/ --record
# python eval.py --device cuda:0 --game BoxingNoFrameskip-v4 --config configs/sacc-multi.yaml --compile --dir models/boxing/sacc-multi/ --record
# python eval.py --device cuda:0 --game BoxingNoFrameskip-v4 --config configs/sacc-multi-coord.yaml --compile --dir models/boxing/sacc-multi-coord/ --record

# MS PACMAN
python eval.py --device cuda:0 --config configs/default.yaml --compile --dir models/mspacman/default/ --record
python eval.py --device cuda:0 --config configs/base.yaml --compile --dir models/mspacman/base/ --record
# python eval.py --device cuda:0 --game MsPacmanNoFrameskip-v4 --config configs/sacc.yaml --compile --dir models/mspacman/sacc/ --record
# python eval.py --device cuda:0 --game MsPacmanNoFrameskip-v4 --config configs/sacc-coord.yaml --compile --dir models/mspacman/sacc-coord/ --record
# python eval.py --device cuda:0 --game MsPacmanNoFrameskip-v4 --config configs/sacc-multi.yaml --compile --dir models/mspacman/sacc-multi/ --record
# python eval.py --device cuda:0 --game MsPacmanNoFrameskip-v4 --config configs/sacc-multi-coord.yaml --compile --dir models/mspacman/sacc-multi-coord/ --record

# KUNGFU MASTER
python eval.py --device cuda:0 --config configs/default.yaml --compile --dir models/kungfumaster/default/ --record
python eval.py --device cuda:0 --config configs/base.yaml --compile --dir models/kungfumaster/base/ --record
# python eval.py --device cuda:0 --game KungFuMasterNoFrameskip-v4 --config configs/sacc.yaml --compile --dir models/kungfumaster/sacc/ --record
# python eval.py --device cuda:0 --game KungFuMasterNoFrameskip-v4 --config configs/sacc-coord.yaml --compile --dir models/kungfumaster/sacc-coord/ --record
# python eval.py --device cuda:0 --game KungFuMasterNoFrameskip-v4 --config configs/sacc-multi.yaml --compile --dir models/kungfumaster/sacc-multi/ --record
# python eval.py --device cuda:0 --game KungFuMasterNoFrameskip-v4 --config configs/sacc-multi-coord.yaml --compile --dir models/kungfumaster/sacc-multi-coord/ --record

# DEFENDER
python eval.py --device cuda:0 --config configs/default.yaml --compile --dir models/defender/default/ --record
python eval.py --device cuda:0 --config configs/base.yaml --compile --dir models/defender/base/ --record
# python eval.py --device cuda:0 --game DefenderNoFrameskip-v4 --config configs/sacc.yaml --compile --dir models/defender/sacc/ --record
# python eval.py --device cuda:0 --game DefenderNoFrameskip-v4 --config configs/sacc-coord.yaml --compile --dir models/defender/sacc-coord/ --record
# python eval.py --device cuda:0 --game DefenderNoFrameskip-v4 --config configs/sacc-multi.yaml --compile --dir models/defender/sacc-multi/ --record
# python eval.py --device cuda:0 --game DefenderNoFrameskip-v4 --config configs/sacc-multi-coord.yaml --compile --dir models/defender/sacc-multi-coord/ --record

# SPACE INVADERS
python eval.py --device cuda:0 --config configs/default.yaml --compile --dir models/spaceinvaders/default/ --record
python eval.py --device cuda:0 --config configs/base.yaml --compile --dir models/spaceinvaders/base/ --record
# python eval.py --device cuda:0 --game SpaceInvadersNoFrameskip-v4 --config configs/sacc.yaml --compile --dir models/spaceinvaders/sacc/ --record
# python eval.py --device cuda:0 --game SpaceInvadersNoFrameskip-v4 --config configs/sacc-coord.yaml --compile --dir models/spaceinvaders/sacc-coord/ --record
# python eval.py --device cuda:0 --game SpaceInvadersNoFrameskip-v4 --config configs/sacc-multi.yaml --compile --dir models/spaceinvaders/sacc-multi/ --record
# python eval.py --device cuda:0 --game SpaceInvadersNoFrameskip-v4 --config configs/sacc-multi-coord.yaml --compile --dir models/spaceinvaders/sacc-multi-coord/ --record

