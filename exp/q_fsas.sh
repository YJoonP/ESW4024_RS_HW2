#!/bin/bash
# FutureSAS screen on A2 (single seed) vs SASRec single seed (stk_sa_A2 0.1248 alone)
cd /data/youngjoon/recommendation
L=logs/s16/fsas.log
exp/g16.sh $L exp/gen_member.py fsas_f25 py:rs.futuresas.FutureSAS "{}" A2
exp/g16.sh $L exp/gen_member.py fsas_f40 py:rs.futuresas.FutureSAS "{\"frac\": 0.4, \"kmax\": 60}" A2
for m in fsas_f25 fsas_f40; do BM=$m BW=A2 exp/g16.sh $L exp/e_single.py; done
echo FSDONE >> $L
