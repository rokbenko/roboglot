"""`robolab:mock`: the real transport over the real far end, with a small world behind it.

THE CONTRACT (lane A builds this). `FakeWorld` starts `farend/world.py` as a child process on this
Python, reads the port off its first line, and ends it with the transport. Nothing here answers
for the simulator: what the mock does, the world did (`farend/world.py`).
"""

from __future__ import annotations
