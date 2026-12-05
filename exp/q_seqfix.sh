#!/bin/bash
# Under-trained sequential members: longer BERT4Rec / GRU4Rec on A2 (single seed) vs current x_bert / x_gru
cd /data/youngjoon/recommendation
L=logs/s16/seqfix.log
while pgrep -u youngjoon -f e_rerank_l > /dev/null; do sleep 20; done
exp/g16.sh $L exp/gen_member.py bert_e4k py:rs.neural.BERT4Rec "{\"epochs\": 4000}" A2
exp/g16.sh $L exp/gen_member.py bert_e4k_m2 py:rs.neural.BERT4Rec "{\"epochs\": 4000, \"mask_p\": 0.2, \"last_p\": 0.3}" A2
exp/g16.sh $L exp/gen_member.py gru_e1k py:rs.extra2.GRU4Rec "{\"epochs\": 1100, \"lr\": 0.003, \"dropout\": 0.3, \"horizon\": 5, \"use_rating\": true, \"target_min_rating\": 4.0}" A2
for m in x_bert bert_e4k bert_e4k_m2 x_gru gru_e1k; do BM=$m BW=A2 exp/g16.sh $L exp/e_single.py; done
echo SFDONE >> $L
