#!/bin/bash
# re-check other base members against the NEW base (fa = fae_mc1_ep150_hz4)
cd /data/youngjoon/recommendation
L=logs/s16/base3.log
W=A,A2,A3,A4,A5,A6,full
exp/g16.sh $L exp/gen_member.py faeh4_h300 py:rs.extra.FutureAE '{"min_cut": 0.1, "epochs": 150, "horizon": 0.4, "hidden": 300}' $W 0,1,2
exp/g16.sh $L exp/gen_member.py faeh4_h400_ep200 py:rs.extra.FutureAE '{"min_cut": 0.1, "epochs": 200, "horizon": 0.4, "hidden": 400}' $W 0,1,2
exp/g16.sh $L exp/gen_member.py faeh4_l2_ep100 py:rs.extra.FutureAE '{"min_cut": 0.1, "epochs": 100, "horizon": 0.4, "layers": 2}' $W 0,1,2
exp/g16.sh $L exp/gen_member.py sknn_k150_lv40_b0 py:rs.extra.SeqKNN '{"k": 150, "lam_v": 40.0, "back": 0.0}' $W
exp/g16.sh $L exp/gen_member.py sknn_lv40_b1 py:rs.extra.SeqKNN '{"lam_v": 40.0, "back": 0.1}' $W
exp/g16.sh $L exp/gen_member.py sknn_lv80 py:rs.extra.SeqKNN '{"lam_v": 80.0}' $W
STK3=1 BASEREPL=fa:fae_mc1_ep150_hz4 CANDS=fa:faeh4_h300,fa:faeh4_h400_ep200,fa:faeh4_l2_ep100,sk:sknn_k150_lv40_b0,sk:sknn_lv40_b1,sk:sknn_lv80,sk:sknn_lu1_lv40,sl:sl_t2,add:faeh5_ep150,add:fae_mc05_ep150 exp/g16.sh logs/s16/base_repl6.log exp/e_base_repl.py
echo B3DONE >> $L
