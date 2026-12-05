#!/bin/bash
# FutureAE with weak targets for watched-but-not-liked future items (tgt_low), on top of the new best (mc .1, ep150, hz .4)
cd /data/youngjoon/recommendation
L=logs/s16/fae_sweep3.log
W=A,A2,A3,A4,A5,A6,full
g() { exp/g16.sh $L exp/gen_member.py $1 py:rs.extra.FutureAE "$2" $W 0,1,2; }
g faeh4_tl1 '{"min_cut": 0.1, "epochs": 150, "horizon": 0.4, "tgt_low": 0.1}'
g faeh4_tl3 '{"min_cut": 0.1, "epochs": 150, "horizon": 0.4, "tgt_low": 0.3}'
g faeh4_tl10 '{"min_cut": 0.1, "epochs": 150, "horizon": 0.4, "tgt_low": 1.0}'
g faeh4_ep200 '{"min_cut": 0.1, "epochs": 200, "horizon": 0.4}'
g faeh5_ep150 '{"min_cut": 0.1, "epochs": 150, "horizon": 0.5}'
STK3=1 CANDS=fa:fae_mc1_ep150_hz4,fa:faeh4_tl1,fa:faeh4_tl3,fa:faeh4_tl10,fa:faeh4_ep200,fa:faeh5_ep150,add:faeh4_tl10,add:faeh4_tl3 exp/g16.sh logs/s16/base_repl4.log exp/e_base_repl.py
echo F3DONE >> $L
