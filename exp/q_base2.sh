#!/bin/bash
# training-amount re-check for other neural base members (VAE, LightGCN), 3 seeds, then base-RRF replacement test
cd /data/youngjoon/recommendation
L=logs/s16/base2.log
W=A,A2,A3,A4,A5,A6,full
for e in 75 150 600; do exp/g16.sh $L exp/gen_member.py vae_ep$e py:rs.vae.MultVAE "{\"epochs\": $e}" $W 0,1,2; done
exp/g16.sh $L exp/gen_member.py vae_b5 py:rs.vae.MultVAE "{\"beta\": 0.5}" $W 0,1,2
for e in 200 1200; do exp/g16.sh $L exp/gen_member.py gcn_ep$e py:rs.gcn.LightGCN "{\"epochs\": $e, \"loss\": \"ssm\", \"n_neg\": 256}" $W 0,1,2; done
STK3=1 CANDS=va:vae_ep75,va:vae_ep150,va:vae_ep600,va:vae_b5,gc:gcn_ep200,gc:gcn_ep1200 exp/g16.sh logs/s16/base_repl3.log exp/e_base_repl.py
echo B2DONE >> $L
