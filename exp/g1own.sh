#!/bin/bash
# like g1.sh but only refuses if GPU 1 has a process owned by someone other than me
cd ~/recommendation; log=$1; shift
for p in $(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader); do
  o=$(ps -o user= -p $p 2>/dev/null); if [ -n "$o" ] && [ "$o" != "youngjoon" ]; then echo "GUARD: GPU 1 used by $o, skip: $*" >> "$log"; exit 3; fi
done
PYTHONPATH=.:exp .venv/bin/python "$@" >> "$log" 2>&1
