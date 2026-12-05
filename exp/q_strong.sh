#!/bin/bash
# stronger single-member variants (from earlier single-model tuning) on A-like windows + full; 3 seeds for neural ones
cd /data/youngjoon/recommendation
L=logs/s16/strong.log
W=A,A2,A3,A4,A5,A6,full
exp/g16.sh $L exp/gen_member.py fae_mc1 py:rs.extra.FutureAE "{\"min_cut\": 0.1}" $W 0,1,2
exp/g16.sh $L exp/gen_member.py fae_mc1_lr3 py:rs.extra.FutureAE "{\"min_cut\": 0.1, \"lr\": 0.003}" $W 0,1,2
exp/g16.sh $L exp/gen_member.py sknn_lu1_lv40 py:rs.extra.SeqKNN "{\"lam_u\": 0.1, \"lam_v\": 40.0}" $W
exp/g16.sh $L exp/gen_member.py sknn_lw0 py:rs.extra.SeqKNN "{\"low_w\": 0.0}" $W
echo GEN1DONE >> $L
exp/g16.sh $L exp/gen_member.py sas_d128 sas "{\"epochs\": 1100, \"lr\": 0.003, \"dropout\": 0.3, \"horizon\": 5, \"use_rating\": true, \"target_min_rating\": 4.0, \"dim\": 128}" $W 0,1,2
echo GEN2DONE >> $L
