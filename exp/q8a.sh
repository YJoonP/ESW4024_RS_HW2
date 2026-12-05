#!/bin/bash
cd ~/recommendation; L=logs/s8/q8a.log
for k in 1 2 3 4 5 6; do
  ./guard_run.sh 1 $L -- rs.run_member vae10 vae "{}" C$k cuda:1 0,1,2,3,4,5,6,7,8,9 || exit 3
  ./guard_run.sh 1 $L -- rs.run_member recvae recvae "{}" C$k cuda:1 || exit 3
done
echo VAEDONE >> $L
for w in A B; do
  ./guard_run.sh 1 $L -- rs.run_member m_gcn_ssm256_ep600_s3to9 gcn "{\"epochs\":600,\"loss\":\"ssm\",\"n_neg\":256}" $w cuda:1 3,4,5,6,7,8,9 || exit 3
done
echo ALLDONE >> $L
