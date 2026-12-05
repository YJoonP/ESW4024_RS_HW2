#!/bin/bash
# generate gru_e1k and i2v_all on all A-like windows + full, then screen them inside reranker v2
cd /data/youngjoon/recommendation
L=logs/s16/newmem2.log
W=A,A3,A4,A5,A6,full
exp/g16.sh $L exp/gen_member.py i2v_all py:rs.item2vec.Item2Vec "{\"target_min_rating\": null}" $W
exp/g16.sh $L exp/gen_member.py gru_e1k py:rs.extra2.GRU4Rec "{\"epochs\": 1100, \"lr\": 0.003, \"dropout\": 0.3, \"horizon\": 5, \"use_rating\": true, \"target_min_rating\": 4.0}" $W
while pgrep -u youngjoon -f e_rerank_gb > /dev/null; do sleep 20; done
STK3=1 NEW=i2v_all,gru_e1k EACH=1 REPL=x_gru:gru_e1k NN=5 exp/g16.sh $L exp/e_rerank_m.py
echo NM2DONE >> $L
