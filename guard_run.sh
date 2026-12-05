#!/bin/bash
# usage: guard_run.sh <gpu> <log> -- <python -m args...>
# refuses to start if GPU <gpu> has a compute process owned by another user
g=$1; log=$2; shift 3
cd ~/recommendation
for p in $(nvidia-smi -i $g --query-compute-apps=pid --format=csv,noheader); do
  o=$(ps -o user= -p $p 2>/dev/null); if [ -n "$o" ] && [ "$o" != "youngjoon" ]; then echo "GUARD: GPU $g used by $o, skip: $*" >> "$log"; exit 3; fi
done
.venv/bin/python -m "$@" >> "$log" 2>&1
