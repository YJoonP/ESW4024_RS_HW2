cd /data/youngjoon/recommendation
until grep -q FAEDONE logs/s16/fae_sweep.log; do sleep 15; done
C=fa:fae_mc05,fa:fae_mc1_h1200,fa:fae_mc1_ep150,fa:fae_mc1_ep600,fa:fae_mc1_do7,fa:fae_mc1_l2,fa:fae_mc1_hz4,fa:fae_mc1_hz15,fa:fae_mc1_lw1,fa:fae_mc1_tau3,fa:fae_mc1_neg5,fa:fae_mc1
: > logs/s16/base_repl2.log
STK3=1 CANDS=$C exp/g16.sh logs/s16/base_repl2.log exp/e_base_repl.py
