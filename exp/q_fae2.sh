#!/bin/bash
# FutureAE sweep 2 around the best single (min_cut .1, 150 epochs)
cd /data/youngjoon/recommendation
L=logs/s16/fae_sweep2.log
W=A,A2,A3,A4,A5,A6,full
g() { exp/g16.sh $L exp/gen_member.py $1 py:rs.extra.FutureAE "$2" $W 0,1,2; }
g fae_mc1_ep100 '{"min_cut": 0.1, "epochs": 100}'
g fae_mc1_ep75 '{"min_cut": 0.1, "epochs": 75}'
g fae_mc1_ep150_hz4 '{"min_cut": 0.1, "epochs": 150, "horizon": 0.4}'
g fae_mc1_ep150_h1200 '{"min_cut": 0.1, "epochs": 150, "hidden": 1200}'
g fae_mc05_ep150 '{"min_cut": 0.05, "epochs": 150}'
g fae_mc1_ep150_do7 '{"min_cut": 0.1, "epochs": 150, "dropout": 0.7}'
g fae_mc1_ep150_b64 '{"min_cut": 0.1, "epochs": 150, "batch": 64}'
echo FAE2DONE >> $L
