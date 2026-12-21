"""The far end: the half of `robolab` that runs in the simulator's own process.

Roboglot needs Python 3.12 and Isaac Sim 5 brings 3.11, so the two never share a process. This
folder is what the simulator's side runs, and it is written for that side: standard library and
numpy, Python 3.11 on, nothing of Roboglot imported anywhere in it (tests/test_robolab_farend.py
holds both). RoboLab's runner loads it by path (`bridge/robolab/`), and `robolab:mock` starts it as
a child process over a small world of its own (`world.py`), so the mock is the real far end with
another engine behind it and not a second implementation that could be kinder.

- `wirecodec.py`: the messages, both directions, and the types they carry.
- `server.py`: the episode's state machine, between the wire and the engine's own thread.
- `world.py`: a tabletop with a kinematic arm, the engine `robolab:mock` runs.
"""
