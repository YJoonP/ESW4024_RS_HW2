#!/bin/bash
cd ~/recommendation; L=logs/s8/q8d.log
./guard_run.sh 1 $L -- rs.run_member recvae recvae "{}" full cuda:1 || { echo FAIL recvae >> $L; exit 3; }
./guard_run.sh 1 $L -- rs.run_member m_gcn_ssm256_ep600_s3to9 gcn "{\"epochs\":600,\"loss\":\"ssm\",\"n_neg\":256}" B cuda:1 3,4,5,6,7,8,9 || { echo FAIL gcnB >> $L; exit 3; }
echo ALLDONE >> $L
