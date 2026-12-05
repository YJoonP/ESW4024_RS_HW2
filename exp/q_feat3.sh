#!/bin/bash
# 11 more feature members (explicit-rating MF, NeuMF, EASE variants, kNN variants, recency VAE, FutureAE2, SLIST recency, 1-layer LightGCN) on A..A6 + full
cd /data/youngjoon/recommendation
L=logs/s16/feat3.log
W=A,A2,A3,A4,A5,A6,full
exp/g16.sh $L exp/gen_member.py r_mf py:rs.ratemf.RatingMF "{}" $W
exp/g16.sh $L exp/gen_member.py r_like py:rs.ratemf.RatingMF "{\"mode\": \"like\"}" $W
exp/g16.sh $L exp/gen_member.py e_plain py:rs.models.EASE "{\"lam\": 500}" $W
exp/g16.sh $L exp/gen_member.py e_like py:rs.models.EASE "{\"lam\": 300, \"min_rating\": 4.0}" $W
exp/g16.sh $L exp/gen_member.py uknn20 py:rs.simple.UserKNN "{\"k\": 20}" $W
exp/g16.sh $L exp/gen_member.py rp3_b3 py:rs.simple.RP3beta "{\"beta\": 0.3}" $W
exp/g16.sh $L exp/gen_member.py sl_t2 py:rs.models.SLIST "{\"tau_rel\": 0.2, \"tau_cap\": 30}" $W
exp/g16.sh $L exp/gen_member.py vae_t3 py:rs.vae.MultVAE "{\"tau_rel\": 0.3}" $W
exp/g16.sh $L exp/gen_member.py fae2 py:rs.extra.FutureAE2 "{}" $W
exp/g16.sh $L exp/gen_member.py neumf py:rs.neural.NeuMF "{}" $W
exp/g16.sh $L exp/gen_member.py gcn_l1 py:rs.gcn.LightGCN "{\"layers\": 1, \"epochs\": 300, \"loss\": \"ssm\", \"n_neg\": 256}" $W
echo ALLDONE >> $L
