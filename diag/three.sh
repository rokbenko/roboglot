# Three machines: two from the start, a third that comes later, one that dies and one that is let go.
. "$(dirname "$0")/common.sh"
MACHINES="1 2"
export PROTOCOL=file:///tmp/protocol.md
key right

title "two machines, each in a window of its own, with the version from before the last change"
version "$OLD"
boot 1
boot 2
window m1 'ssh -p 50983 root@127.0.0.1'
sleep 3
window m2 'ssh -p 50984 root@127.0.0.1'
ends m1 1500 0
ends m2 1500 0
want "machine 1 has the 35 tasks" grep -q 'GATE 1\. ' /tmp/w-m1.txt
want "machine 2 is ready, with its first task alone" grep -q 'MACHINE 2 IS READY' /tmp/w-m2.txt

title "the last change is in place, and then the check, on both"
version "$NEW"
window c check
ends c 1500 0
python3 diag/checker.py "$(run_folder)" check 3 3 0
want "the check's record" test $? = 0
want "it was flown with the last version" with_it "$NEW" "$(run_folder)"parts/check-[123]
want "both have flown a part" test "$(cat "$(run_folder)"parts/check-*.owner | sort -u | wc -l)" = 2

title "the scored run on both, slowly, and a third machine is rented meanwhile"
declared 'Kimi K3.1 Pro'
on_all 'echo 12 > /var/lib/slow'
window s scored <<< go
sleep 1
title "gate 2 wants a word, and that window has nobody who types. So once more with one"
ends s 60 1
echo go | pc scored > /tmp/w-s.txt 2>&1 &
PID[s]=$!
said s 'Machine 1 flies' 200
said s 'Machine 2 flies' 60
boot 3
MACHINES="1 2 3"
window m3 'ssh -p 50985 root@127.0.0.1'
ends m3 1500 0
as_root 3 'touch /var/lib/slow'
said s 'goes from machine . to machine 3' 120
said s 'Machine 3 flies' 120
pc status

title "machine 2 is gone for good, in the middle of its flights"
part=$(grep -l '^2$' "$(run_folder)"parts/scored-*.owner | head -n 1 | xargs basename | sed 's/.owner//')
until_flown "$part" 2 600
sleep 15
pull 2
echo "--- machine 2 had $part, with $(flown "$part") episodes here"
said s 'Machine 2 has not answered since' 300
pc lost 2 <<< no
want "nothing is changed without the word" test ! -e "$(run_folder)machines/2/gone.txt"
pc lost 2 <<< destroyed
said s "Part ${part#*-} goes on on machine" 120
cat "$(run_folder)for-the-notes.txt"

title "machine 1 is let go, though it is well"
sleep 30
as_root 1 'rm -f /var/lib/slow'
pc lost 1 | tail -n 12
want "it is given up, with all of its own here" grep -q 'all of it is here' "$(run_folder)machines/1/gone.txt"
pull 1
as_root 3 'rm -f /var/lib/slow'

title "machine 3 flies the rest alone, and what it sends crawls"
crawls 3 2mbit
ends s 1500 0
want "the scored run is flown" grep -q 'THE SCORED RUN IS FLOWN' /tmp/w-s.txt
want "a network that crawls is not taken for silence" isnt grep -q 'achine 3 has not answered' /tmp/w-s.txt
want "it says what is still to come" grep -q 'GB of videos are still on the machines' /tmp/w-s.txt
python3 diag/checker.py "$(run_folder)" scored 4 40 4
want "the scored run's record: each episode once" test $? = 0
want "it was flown with the last version" with_it "$NEW" "$(run_folder)"parts/scored-[1234]
pc status

title "what machine 2 had flown that nobody knows of"
power 2
back 2 300
as_root 2 "grep -c '\"event\":\"closed\"' /home/robolab/robolab-run/output/$part/ledger.jsonl; tail -n 4 /home/robolab/robolab-run/full-run/log.txt"
pull 2

title "the entry"
as_root 3 'tar -C /home/robolab/robolab-run -czf - output full-run names.sh same-tasks.txt' > /tmp/machine-3.tar.gz
pull 3
PACK_MORE=--rehearsal pc join | tee /tmp/said.txt
want "join ends with 0" test "${PIPESTATUS[0]}" = 0
want "the entry is packed" grep -q 'THE ENTRY IS PACKED' /tmp/said.txt
head -60 "$(run_folder)entry/form.md"
verdict
