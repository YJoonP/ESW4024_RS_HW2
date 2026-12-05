#!/bin/bash
# FutureAE + absolute short-recency input channels (abs_taus in items)
cd /data/youngjoon/recommendation
L=logs/s16/fae_sweep4.log
W=A,A2,A3,A4,A5,A6,full
g() { exp/g16.sh $L exp/gen_member.py $1 py:rs.extra.FutureAE "$2" $W 0,1,2; }
g faeh4_abs3 '{"min_cut": 0.1, "epochs": 150, "horizon": 0.4, "abs_taus": [3]}'
g faeh4_abs3_10 '{"min_cut": 0.1, "epochs": 150, "horizon": 0.4, "abs_taus": [3, 10]}'
g faeh4_abs1_5_20 '{"min_cut": 0.1, "epochs": 150, "horizon": 0.4, "abs_taus": [1, 5, 20]}'
STK3=1 CANDS=fa:fae_mc1_ep150_hz4,fa:faeh4_abs3,fa:faeh4_abs3_10,fa:faeh4_abs1_5_20 exp/g16.sh logs/s16/base_repl5.log exp/e_base_repl.py
echo F4DONE >> $L
