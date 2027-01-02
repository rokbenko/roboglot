# One rented machine, the whole way to the packed entry, with Kimi's stand-in.
. "$(dirname "$0")/common.sh"
MACHINES=1

title "offers, and words that are refused before there is a machine"
pc offers
pc help | head -5
for words in status scored check join enough '' 'lost 2' 'something else'; do
  echo "--- full-run.sh $words"
  # shellcheck disable=SC2086
  pc $words
  want "'$words' ends with 1" test $? = 1
done

title "machine 1, with a wrong key of Nebius, and the version from before the last change"
version "$OLD"
boot 1
key wrong
pc 'ssh -p 50983 root@127.0.0.1 -L 8080:localhost:8080' | tee /tmp/said.txt
want "it ends with 1" test "${PIPESTATUS[0]}" = 1
want "it stops at the key" grep -q 'IT IS NOT THROUGH: stopped key' /tmp/said.txt

title "with the right one, and nothing typed but the script"
key right
as_root 1 'echo 12 > /var/lib/busy'
pc | tee /tmp/said.txt
want "it ends with 0" test "${PIPESTATUS[0]}" = 0
want "gate 1 stands there" grep -q 'GATE 1\. ' /tmp/said.txt
want "the table is there" test -s diag/gate-1.md
want "every file is here" grep -q 'each file held to its sum' /tmp/said.txt
cat diag/gate-1.md

title "what is refused now"
pc scored
want "the scored run wants the check first" test $? = 1
PILOT=gemini pc check
want "no pilot of that name" test $? = 1
MOST_USD=1.5 pc check
want "no half dollars" test $? = 1
pc join
want "nothing to join" test $? = 1
pc status
want "status" test $? = 0

title "the last change is in place. The key of Nebius is refused before the check begins, and another one goes there"
version "$NEW"
as_root 1 'echo right-again > /var/lib/key; touch /var/lib/slow'
window k check
said k 'gets the version that flies' 200
said k 'THE KEY OF NEBIUS IS REFUSED' 900
shut k
key right-again

title "the check, whose window is closed in the middle"
window c1 check
said c1 '[12] in the air' 200
pc check
want "a second window is refused" test $? = 1
sleep 20
shut c1
as_root 1 'rm -f /var/lib/slow'
window c2
ends c2 400 0
want "gate 2 stands there" grep -q 'GATE 2\. ' /tmp/w-c2.txt
want "no task is named" isnt grep -qE 'on-the-slab|in-the-tray|in-the-ring' /tmp/w-c1.txt /tmp/w-c2.txt
python3 diag/checker.py "$(run_folder)" check 3 3 0
want "the check's record" test $? = 0
want "the 35 tasks were flown with the version before" with_it "$OLD" "$(run_folder)"machines/1/same-1
want "the check was flown with the last one" with_it "$NEW" "$(run_folder)"parts/check-[123]

title "the scored run before it may"
pc scored <<< no
want "no go, where the owner says no" test $? = 1
pc scored <<< go
want "it is not declared on GitHub" test $? = 1
export PROTOCOL=file:///tmp/protocol.md
declared 'Claude Opus 5.6'
pc scored
want "another pilot is declared" test $? = 1
declared 'Kimi K3.1 Pro'
pc join
want "nothing to join yet" test $? = 1

title "the scored run, until its money is used up"
export MOST_USD=1
window s1 scored
ends s1 400 1
unset MOST_USD
want "it says so" grep -q 'THE MONEY IS USED UP' /tmp/w-s1.txt
pc status

title "more money, a service that gets busy while flights are in the air, and a word that it is enough"
as_root 1 'echo 10 > /var/lib/slow'
export MOST_USD=50
window s2 scored
unset MOST_USD
said s2 '[12] in the air' 300
as_root 1 'echo 16 > /var/lib/busy'
said s2 'busy or silent .HTTP 529' 300
pc enough
ends s2 900 1
want "it says that nothing flies" grep -q 'NOTHING FLIES' /tmp/w-s2.txt

title "on with it. Then the PC is switched off, and the machine starts anew in the middle of its flights"
as_root 1 'echo 0 > /var/lib/busy; touch /var/lib/slow'
window s3 scored
said s3 'Machine 1 flies' 120
sleep 40
shut s3
flown_then=$(as_root 1 "cat /home/robolab/robolab-run/output/scored-*/ledger.jsonl | grep -c '\"event\":\"closed\"'")
as_root 1 'nohup sh -c "sleep 1; reboot -f" > /dev/null 2>&1 &'
echo "[machine 1 starts anew, with $flown_then episodes]"
sleep 30
back 1 300
as_root 1 'rm -f /var/lib/slow'
sleep 75
flown_now=$(as_root 1 "cat /home/robolab/robolab-run/output/scored-*/ledger.jsonl | grep -c '\"event\":\"closed\"'")
echo "$flown_then episodes before, $flown_now now, and no PC was there"
want "it went on without the PC" test "$flown_now" -gt "$flown_then"

title "the PC is back, and the run comes to its end"
window s4
ends s4 1200 0
want "the scored run is flown" grep -q 'THE SCORED RUN IS FLOWN' /tmp/w-s4.txt
want "the first number that it says is of now and not of before" \
  test "$(grep -m 1 -oE '[0-9]+ of 40 flown' /tmp/w-s4.txt | cut -d' ' -f1)" -ge "$flown_now"
want "no task is named" isnt grep -qE 'on-the-slab|in-the-tray|in-the-ring' /tmp/w-s1.txt /tmp/w-s2.txt /tmp/w-s3.txt /tmp/w-s4.txt
python3 diag/checker.py "$(run_folder)" scored 4 40 2
want "the scored run's record: each episode once" test $? = 0
want "the scored run was flown with the last version" with_it "$NEW" "$(run_folder)"parts/scored-[1234]
pc status

title "the machine is destroyed, and the entry is packed"
pull 1
pc scored | tail -n 12
want "asked again, it is flown" test "${PIPESTATUS[0]}" = 0
PACK_MORE=--rehearsal pc join | tee /tmp/said.txt
want "join ends with 0" test "${PIPESTATUS[0]}" = 0
want "the entry is packed" grep -q 'THE ENTRY IS PACKED' /tmp/said.txt
ls "$(run_folder)" "$(run_folder)entry"
echo "--- is a key in there?"
want "no key came along" no_secret 'stand-in-key-(right|wrong)'
verdict
