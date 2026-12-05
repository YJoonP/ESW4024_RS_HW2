cd /data/youngjoon/recommendation
while pgrep -u youngjoon -f "gen_member.py gcn_ep1200" > /dev/null; do sleep 30; done
[ -f cache/gcn_ep1200_A6.npy ] || exit 1
: > logs/s16/base_repl8.log
STK3=1 BASEREPL=fa:fae_mc1_ep150_hz4 CANDS=gc:gcn_ep1200 exp/g16.sh logs/s16/base_repl8.log exp/e_base_repl.py
