#!/bin/bash
cd ~/recommendation; L=logs/s8/q8e.log
for w in A B; do
  for n in 0.5 1.0; do
    ./guard_run.sh 1 $L -- rs.run_member vae_neg$n vae "{\"neg\":$n}" $w cuda:1 || { echo FAIL >> $L; exit 3; }
    ./guard_run.sh 1 $L -- rs.run_member recvae_neg$n recvae "{\"neg\":$n}" $w cuda:1 || { echo FAIL >> $L; exit 3; }
    ./guard_run.sh 1 $L -- rs.run_member fae_neg$n fae "{\"neg\":$n}" $w cuda:1 || { echo FAIL >> $L; exit 3; }
  done
done
echo ALLDONE >> $L
