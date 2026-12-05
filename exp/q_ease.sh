#!/bin/bash
cd /data/youngjoon/recommendation
L=logs/s16/ease.log
W=A,A2,A3,A4,A5,A6,full
g() { exp/g16.sh $L exp/gen_member.py $1 py:rs.easeneg.EASENeg "$2" $W; }
g en_ref '{}'
g en_l50 '{"lam": 50.0}'
g en_l200 '{"lam": 200.0}'
g en_l400 '{"lam": 400.0}'
g en_n05 '{"neg_w": 0.5}'
g en_low3 '{"low_in": 0.3}'
STK3=1 BASEREPL=fa:fae_mc1_ep150_hz4 CANDS=ea:en_ref,ea:en_l50,ea:en_l200,ea:en_l400,ea:en_n05,ea:en_low3 exp/g16.sh logs/s16/base_repl7.log exp/e_base_repl.py
echo EADONE >> $L
