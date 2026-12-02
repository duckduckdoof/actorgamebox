#!/bin/bash

# This script executes (using 2 gpus at a time) all baselines.

# DEFAULTS
# /home/cwscott3/actorgamebox/kickoff.sh sgf 1 Defender default 1 &
# /home/cwscott3/actorgamebox/kickoff.sh sgf 2 KungFuMaster default 1 &
# 
# wait
# 
# /home/cwscott3/actorgamebox/kickoff.sh sgf 1 MsPacman default 1 &
# /home/cwscott3/actorgamebox/kickoff.sh sgf 2 SpaceInvaders default 1 &
# 
# wait
# 
# /home/cwscott3/actorgamebox/kickoff.sh sgf 0 Pong default 1 &
# /home/cwscott3/actorgamebox/kickoff.sh sgf 1 Breakout default 1 &
# /home/cwscott3/actorgamebox/kickoff.sh sgf 2 Boxing default 1 &
# 
# wait

# SACCADES + SACCADE COORDS
/home/cwscott3/actorgamebox/kickoff.sh mods 1 Defender sacc-slow 1 &
/home/cwscott3/actorgamebox/kickoff.sh mods 2 Defender sacc-coord-slow 1 &

wait

/home/cwscott3/actorgamebox/kickoff.sh mods 1 KungFuMaster sacc-slow 1 &
/home/cwscott3/actorgamebox/kickoff.sh mods 2 KungFuMaster sacc-coord-slow 1 &

wait

/home/cwscott3/actorgamebox/kickoff.sh mods 1 MsPacman sacc-slow 1 &
/home/cwscott3/actorgamebox/kickoff.sh mods 2 MsPacman sacc-coord-slow 1 &

wait

/home/cwscott3/actorgamebox/kickoff.sh mods 1 SpaceInvaders sacc-slow 1 &
/home/cwscott3/actorgamebox/kickoff.sh mods 2 SpaceInvaders sacc-coord-slow 1 &

wait

/home/cwscott3/actorgamebox/kickoff.sh mods 1 Breakout sacc-slow 1 &
/home/cwscott3/actorgamebox/kickoff.sh mods 2 Breakout sacc-coord-slow 1 &

wait

/home/cwscott3/actorgamebox/kickoff.sh mods 1 Boxing sacc-slow 1 &
/home/cwscott3/actorgamebox/kickoff.sh mods 2 Boxing sacc-coord-slow 1 &

wait

/home/cwscott3/actorgamebox/kickoff.sh mods 1 Pong sacc-slow 1 &
/home/cwscott3/actorgamebox/kickoff.sh mods 2 Pong sacc-coord-slow 1 &

wait

# MULTIRES SACCADE + COORDS
/home/cwscott3/actorgamebox/kickoff.sh mods 1 Defender sacc-multi-slow 1 &
/home/cwscott3/actorgamebox/kickoff.sh mods 2 Defender sacc-multi-coord-slow 1 &

wait

/home/cwscott3/actorgamebox/kickoff.sh mods 1 KungFuMaster sacc-multi-slow 1 &
/home/cwscott3/actorgamebox/kickoff.sh mods 2 KungFuMaster sacc-multi-coord-slow 1 &

wait

/home/cwscott3/actorgamebox/kickoff.sh mods 1 MsPacman sacc-multi-slow 1 &
/home/cwscott3/actorgamebox/kickoff.sh mods 2 MsPacman sacc-multi-coord-slow 1 &

wait

/home/cwscott3/actorgamebox/kickoff.sh mods 1 SpaceInvaders sacc-multi-slow 1 &
/home/cwscott3/actorgamebox/kickoff.sh mods 2 SpaceInvaders sacc-multi-coord-slow 1 &

wait

/home/cwscott3/actorgamebox/kickoff.sh mods 1 Breakout sacc-multi-slow 1 &
/home/cwscott3/actorgamebox/kickoff.sh mods 2 Breakout sacc-multi-coord-slow 1 &

wait

/home/cwscott3/actorgamebox/kickoff.sh mods 1 Boxing sacc-multi-slow 1 &
/home/cwscott3/actorgamebox/kickoff.sh mods 2 Boxing sacc-multi-coord-slow 1 &

wait

/home/cwscott3/actorgamebox/kickoff.sh mods 1 Pong sacc-multi-slow 1 &
/home/cwscott3/actorgamebox/kickoff.sh mods 2 Pong sacc-multi-coord-slow 1 &

