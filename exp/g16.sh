#!/bin/bash
# eslab16 runner: GPU 1 only. usage: exp/g16.sh <log> <script.py> [args...]
# refuses if GPU 1 has a compute process owned by another user
cd /data/youngjoon/recommendation; log=$1; shift
for p in $(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader); do
  o=$(ps -o user= -p $p 2>/dev/null); if [ -n "$o" ] && [ "$o" != "youngjoon" ]; then echo "GUARD: GPU 1 used by $o, skip: $*" >> "$log"; exit 3; fi
done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 DEV=cuda:0
PYTHONPATH=.:exp .venv/bin/python "$@" >> "$log" 2>&1
