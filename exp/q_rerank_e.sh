#!/bin/bash
cd /data/youngjoon/recommendation
until grep -q ALLDONE logs/s16/feat2.log; do sleep 30; done
L=logs/s16/rerank_e.log; : > $L
X9=fp_a,tr_a,dae,fism,srgnn,ngcf,sg_e.1_c.2,ssept_p0.3,conv_b
X8=x_sr,x_fknn,x_rp3,x_uknn,x_ials,x_recvae,x_gru,x_bert
AWS=A,A2,A3,A4,A5,A6 EXTRA=$X9 NOITEM=1 STK3=1 exp/g16.sh $L exp/e_rerank_e.py
AWS=A,A2,A3,A4,A5,A6 EXTRA=$X9,$X8 NOITEM=1 STK3=1 exp/g16.sh $L exp/e_rerank_e.py
echo RRDONE >> $L
