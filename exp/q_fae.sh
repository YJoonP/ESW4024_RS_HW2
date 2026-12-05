#!/bin/bash
# FutureAE sweep (fast: ~6 s per seed per window), 3 seeds, A-like windows + full
cd /data/youngjoon/recommendation
L=logs/s16/fae_sweep.log
W=A,A2,A3,A4,A5,A6,full
until grep -q GEN1DONE logs/s16/strong.log; do sleep 15; done
g() { exp/g16.sh $L exp/gen_member.py $1 py:rs.extra.FutureAE "$2" $W 0,1,2; }
g fae_mc05 '{"min_cut": 0.05}'
g fae_mc1_h1200 '{"min_cut": 0.1, "hidden": 1200}'
g fae_mc1_ep150 '{"min_cut": 0.1, "epochs": 150}'
g fae_mc1_ep600 '{"min_cut": 0.1, "epochs": 600}'
g fae_mc1_do7 '{"min_cut": 0.1, "dropout": 0.7}'
g fae_mc1_l2 '{"min_cut": 0.1, "layers": 2}'
g fae_mc1_hz4 '{"min_cut": 0.1, "horizon": 0.4}'
g fae_mc1_hz15 '{"min_cut": 0.1, "horizon": 0.15}'
g fae_mc1_lw1 '{"min_cut": 0.1, "low_w": 1.0}'
g fae_mc1_tau3 '{"min_cut": 0.1, "tau_rel": 0.3}'
g fae_mc1_neg5 '{"min_cut": 0.1, "neg": 0.5}'
echo FAEDONE >> $L
