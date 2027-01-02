"""type_it.py ADDRESS SECRET...: a person at a terminal, who types each secret when full-run.sh asks for one, and Enter twice."""
import os
import pty
import sys
import time

address, secrets = sys.argv[1], [one.encode() for one in sys.argv[2:]]
pid, screen = pty.fork()
if pid == 0:
    os.execvp("bash", ["bash", "diag/full-run.sh", *([address] if address else [])])
shown, typed = b"", 0
while True:
    try:
        more = os.read(screen, 4096)
    except OSError:
        break
    if not more:
        break
    shown += more
    sys.stdout.buffer.write(more)
    sys.stdout.buffer.flush()
    if typed < len(secrets) and shown.count(b"while you do:") == typed + 1:
        time.sleep(0.5)
        # a long one goes on in a second line, as a terminal wraps it
        half = len(secrets[typed]) // 2
        os.write(screen, secrets[typed][:half] + b"\n" + secrets[typed][half:] + b"\n\n")
        typed += 1
sys.exit(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))
