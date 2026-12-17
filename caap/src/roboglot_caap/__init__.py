"""roboglot-caap: programs an LLM writes for a robot arm, tried in a test bench and then run with
no LLM calls.

CaaP (https://github.com/rokbenko/caap) did this for an SO-101: an LLM wrote one Python program
for a task, a test bench tried it, and the file that passed ran on the arm with no LLM in the loop.
It comes into Roboglot here, as a package of its own beside the core and the adapters. It is no
adapter: it declares no `roboglot.adapters` entry point, `roboglot[robots]` leaves it out, and the
core never imports it. `roboglot[caap]` installs it with its bench.
"""

from __future__ import annotations

__version__ = "0.37.0"
