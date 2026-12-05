#!/bin/bash
# forward skip-gram member screen on A2 (single seed)
cd /data/youngjoon/recommendation
L=logs/s16/i2v.log
while pgrep -u youngjoon -f q_seqfix > /dev/null; do sleep 20; done
exp/g16.sh $L exp/gen_member.py i2v_w5 py:rs.item2vec.Item2Vec "{}" A2
exp/g16.sh $L exp/gen_member.py i2v_w10_m20 py:rs.item2vec.Item2Vec "{\"window\": 10, \"last_m\": 20, \"decay\": 0.9}" A2
exp/g16.sh $L exp/gen_member.py i2v_both py:rs.item2vec.Item2Vec "{\"both_dirs\": true}" A2
exp/g16.sh $L exp/gen_member.py i2v_all py:rs.item2vec.Item2Vec "{\"target_min_rating\": null}" A2
for m in x_sr i2v_w5 i2v_w10_m20 i2v_both i2v_all; do BM=$m BW=A2 exp/g16.sh $L exp/e_single.py; done
echo I2DONE >> $L
