#!/bin/bash
# SASRec epochs screen on A2 (single seed) vs current 1100 epochs (stk_sa_A2 single seed alone 0.1248)
cd /data/youngjoon/recommendation
L=logs/s16/sasep.log
B='"lr": 0.003, "dropout": 0.3, "horizon": 5, "use_rating": true, "target_min_rating": 4.0'
for e in 200 400 700; do exp/g16.sh $L exp/gen_member.py sas_ep$e sas "{\"epochs\": $e, $B}" A2; done
exp/g16.sh $L exp/gen_member.py sas_ep400_do5 sas "{\"epochs\": 400, \"lr\": 0.003, \"dropout\": 0.5, \"horizon\": 5, \"use_rating\": true, \"target_min_rating\": 4.0}" A2
for m in sas_ep200 sas_ep400 sas_ep700 sas_ep400_do5; do BM=$m BW=A2 exp/g16.sh $L exp/e_single.py; done
echo SEDONE >> $L
