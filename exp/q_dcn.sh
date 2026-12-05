#!/bin/bash
cd /data/youngjoon/recommendation
L=logs/s16/rerank_dcn.log
while pgrep -u youngjoon -f "e_rerank_m.py" > /dev/null; do sleep 20; done
STK3=1 ARCHM=dcn+set NN=5 exp/g16.sh $L exp/e_rerank_m2.py
STK3=1 ARCHM=dcn NN=5 exp/g16.sh $L exp/e_rerank_m2.py
echo DCNDONE >> $L
STK3=1 ARCHM=both SVDK=8 NN=5 exp/g16.sh $L exp/e_rerank_m2.py
STK3=1 ARCHM=both SVDK=16 NN=5 exp/g16.sh $L exp/e_rerank_m2.py
echo SVDDONE >> $L
STK3=1 ARCHM=both TE=20 NN=5 exp/g16.sh $L exp/e_rerank_m2.py
STK3=1 ARCHM=both TE=100 NN=5 exp/g16.sh $L exp/e_rerank_m2.py
echo TEDONE >> $L
