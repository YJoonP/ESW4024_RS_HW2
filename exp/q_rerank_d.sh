#!/bin/bash
# waits for the new-member queue, then validates the reranker with extra member features
cd /data/youngjoon/recommendation
until grep -q ALLDONE logs/s16/newfeat.log; do sleep 30; done
: > logs/s16/rerank_d.log
EXTRA=fp_a,tr_a,dae,fism,srgnn,ngcf,sg_e.1_c.2,ssept_p0.3,conv_b NOITEM=1 STK3=1 exp/g16.sh logs/s16/rerank_d.log exp/e_rerank_d.py
echo RRDONE >> logs/s16/rerank_d.log
