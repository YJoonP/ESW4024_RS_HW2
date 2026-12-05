#!/bin/bash
cd ~/recommendation; L=logs/s8/q8c.log
while ! grep -q "ALLDONE\|GUARD" logs/s8/q8a.log; do sleep 20; done
grep -q GUARD logs/s8/q8a.log && exit 3
./guard_run.sh 1 $L -- rs.run_member recvae recvae "{}" full cuda:1 || exit 3
echo ALLDONE >> $L
