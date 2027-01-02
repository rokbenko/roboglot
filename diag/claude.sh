# Claude as the pilot, by a stand-in with a subscription whose limits are used up in three ways.
. "$(dirname "$0")/common.sh"
MACHINES=1
export PROTOCOL=file:///tmp/protocol.md
limit() { as_root 1 "echo '{\"share\": $1, \"resets\": '\$((\$(date +%s) + $2))', \"how\": \"$3\"}' > /var/lib/limits.json"; echo "[the five hours are used to $1, for $2 s]"; }

title "the token is typed, first a part of it, then one that is refused"
echo "" > /tmp/env
boot 1
export PILOT=claude
python3 diag/type_it.py 'ssh -p 50983 root@127.0.0.1' too-short stand-in-token-wrong-0123456789-0123456789-0123456789 > /tmp/said.txt
want "it ends with 1" test $? = 1
cut -c1-250 /tmp/said.txt
want "it stops at the token" grep -q 'IT IS NOT THROUGH: stopped key' /tmp/said.txt
want "nothing of it was shown" isnt grep -q 'stand-in-token' /tmp/said.txt

title "another one, and on to the practice tasks. The check is typed too early, and then a word that it is enough"
as_root 1 'touch /var/lib/slow'
python3 diag/type_it.py '' stand-in-token-right-0123456789-0123456789-0123456789 > /tmp/w-t.txt 2>&1 &
PID[t]=$!
said t 'at once: with the first flight|One at a time' 900
pc check
want "gate 1 comes first" test $? = 1
sleep 5
pc enough
ends t 600 1
want "it says that not all are flown" grep -q 'THE 35 TASKS ARE NOT ALL FLOWN' /tmp/w-t.txt
cat diag/gate-1.md
as_root 1 'rm -f /var/lib/slow'
unset PILOT

title "the check on that machine, with the five hours used up before a part begins"
limit 1 100 limit
window c check
said c 'begins no flight just now: a usage limit' 150
ends c 600 0
want "gate 2 stands there" grep -q 'GATE 2\. ' /tmp/w-c.txt

title "the scored run: another pilot, another name on the page"
declared 'Kimi K3.1 Pro'
pc scored <<< go
want "another pilot is declared" test $? = 1
PILOT=kimi pc scored
want "Kimi cannot go on with Claude's check" test $? = 1
declared 'Claude Opus 5.6'
as_root 1 'touch /var/lib/slow'
window s scored
said s 'Machine 1 flies' 200
sleep 40
limit 1 90 wait
said s 'usage limit of the Claude subscription is used up' 120
sleep 60
limit 1 90 limit
sleep 100
limit 0.93 60 limit
sleep 70
as_root 1 'rm -f /var/lib/slow'
ends s 1500 0
want "the scored run is flown" grep -q 'THE SCORED RUN IS FLOWN' /tmp/w-s.txt
want "no dollars are named" isnt grep -q 'at Nebius' /tmp/w-s.txt
python3 diag/checker.py "$(run_folder)" scored 4 40 0
want "no episode was lost to a limit" test $? = 0
as_root 1 "cat /home/robolab/robolab-run/output/scored-*/ledger.jsonl | grep -oE '\"event\":\"(wait|resume|waiting)\"' | sort | uniq -c"

title "the entry"
pull 1
PACK_MORE=--rehearsal pc join | tee /tmp/said.txt
want "join ends with 0" test "${PIPESTATUS[0]}" = 0
want "no token came along" no_secret 'stand-in-token-(right|wrong)'
verdict
