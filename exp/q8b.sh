#!/bin/bash
cd ~/recommendation; L=logs/s8/q8b.log
while ! grep -q "ALLDONE\|GUARD" logs/s8/q8a.log; do sleep 20; done
grep -q GUARD logs/s8/q8a.log && exit 3
for k in 1 2 3 4 5 6; do
  ./guard_run.sh 1 $L -- rs.run_member fae10 fae "{}" C$k cuda:1 0,1,2,3,4,5,6,7,8,9 || exit 3
  ./guard_run.sh 1 $L -- rs.run_member faemc10 fae "{\"min_cut\":0.1}" C$k cuda:1 0,1,2,3,4,5,6,7,8,9 || exit 3
done
echo ALLDONE >> $L
