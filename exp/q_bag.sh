#!/bin/bash
# extra seeds on A2: does bagging beyond 3 seeds help members alone / in the ensemble?
cd /data/youngjoon/recommendation
L=logs/s16/bag.log
exp/g16.sh $L exp/gen_bag_more.py va A2 3,4,5,6,7,8
exp/g16.sh $L exp/gen_bag_more.py fa A2 3,4,5
BM=va BW=A2 exp/g16.sh $L exp/e_bag.py
BM=fa BW=A2 exp/g16.sh $L exp/e_bag.py
exp/g16.sh $L exp/gen_bag_more.py sa A2 3,4,5
BM=sa BW=A2 exp/g16.sh $L exp/e_bag.py
echo BAGDONE >> $L
