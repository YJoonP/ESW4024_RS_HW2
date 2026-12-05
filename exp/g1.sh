#!/bin/bash
# usage: g1.sh <log> <script.py> [args]  -- runs on GPU 1 only if no compute process is on it
cd ~/recommendation
log=$1; shift
n=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader | grep -c .)
if [ "$n" -ne 0 ]; then echo "GUARD: GPU 1 busy ($n procs), skip: $*" >> "$log"; exit 3; fi
PYTHONPATH=.:exp .venv/bin/python "$@" >> "$log" 2>&1
