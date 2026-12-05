#!/bin/bash
# after A5/A6 exist: 8 more feature members on A..A6 + full, then reranker LOAO over 6 A-like windows
cd /data/youngjoon/recommendation
until grep -q ALLDONE logs/s16/a56.log; do sleep 30; done
L=logs/s16/feat2.log
W=A,A2,A3,A4,A5,A6,full
exp/g16.sh $L exp/gen_member.py x_sr py:rs.extra2.SeqRules "{}" $W
exp/g16.sh $L exp/gen_member.py x_fknn py:rs.extra2.FutureKNN "{}" $W
exp/g16.sh $L exp/gen_member.py x_rp3 py:rs.simple.RP3beta "{}" $W
exp/g16.sh $L exp/gen_member.py x_uknn py:rs.simple.UserKNN "{}" $W
exp/g16.sh $L exp/gen_member.py x_ials py:rs.extra2.IALS "{}" $W
exp/g16.sh $L exp/gen_member.py x_recvae py:rs.recvae.RecVAE "{}" $W
exp/g16.sh $L exp/gen_member.py x_gru py:rs.extra2.GRU4Rec "{\"epochs\": 300, \"lr\": 0.003, \"dropout\": 0.3, \"horizon\": 5, \"use_rating\": true, \"target_min_rating\": 4.0}" $W
exp/g16.sh $L exp/gen_member.py x_bert py:rs.neural.BERT4Rec "{}" $W
echo ALLDONE >> $L
