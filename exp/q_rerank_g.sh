#!/bin/bash
# after feat3: screen the new members as reranker features (users-disjoint LOAO on A..A6)
cd /data/youngjoon/recommendation
until grep -q ALLDONE logs/s16/feat3.log; do sleep 30; done
L=logs/s16/rerank_g.log
NEW=""
for m in r_mf r_like e_plain e_like uknn20 rp3_b3 sl_t2 vae_t3 fae2 neumf gcn_l1; do
  ok=1; for w in A A2 A3 A4 A5 A6; do [ -f cache/${m}_$w.npy ] || ok=0; done; [ -f cache/full_$m.npy ] || ok=0
  if [ $ok = 1 ]; then NEW=$NEW,$m; else echo "missing $m" >> $L; fi
done
NEW=${NEW#,}; echo "NEW=$NEW" >> $L
NEW=$NEW NN=4 NOITEM=1 STK3=1 exp/g16.sh $L exp/e_rerank_g.py
echo RGDONE >> $L
