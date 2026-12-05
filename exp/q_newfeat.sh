#!/bin/bash
# queue: new members on A3,A4,full (configs identical to the A/A2 runs)
L=logs/s16/newfeat.log
W=A3,A4,full
exp/g16.sh $L exp/gen_member.py fp_a fpmc "{\"mode\": \"fpmc\", \"epochs\": 60, \"K\": 5}" $W
exp/g16.sh $L exp/gen_member.py tr_a fpmc "{\"mode\": \"trans\", \"epochs\": 60, \"K\": 5}" $W
exp/g16.sh $L exp/gen_member.py dae dae "{}" $W
exp/g16.sh $L exp/gen_member.py fism fism "{}" $W
exp/g16.sh $L exp/gen_member.py srgnn srgnn "{}" $W
exp/g16.sh $L exp/gen_member.py ngcf ngcf "{\"epochs\": 300, \"loss\": \"ssm\", \"n_neg\": 256}" $W
exp/g16.sh $L exp/gen_member.py sg_e.1_c.2 simgcl "{\"epochs\": 600, \"loss\": \"ssm\", \"n_neg\": 256, \"eps\": 0.1, \"cl_w\": 0.2}" $W
exp/g16.sh $L exp/gen_member.py ssept_p0.3 ssept "{\"epochs\": 1100, \"lr\": 0.003, \"dropout\": 0.3, \"horizon\": 5, \"use_rating\": true, \"target_min_rating\": 4.0, \"sse_p\": 0.3}" $W
exp/g16.sh $L exp/gen_member.py conv_b conv "{\"epochs\": 1100, \"lr\": 0.003, \"dropout\": 0.3, \"horizon\": 5, \"use_rating\": true, \"target_min_rating\": 4.0}" $W
echo ALLDONE >> $L
