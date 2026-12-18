"""roboglot-caap: Python programs that drive an SO-101 arm through Roboglot's real backend, with
CaaP's skills, planner and sandbox, and a dry run before the arm.

CaaP (https://github.com/rokbenko/caap) had an LLM write one Python program for a task on an
SO-101, and the program then ran on the arm with no LLM in the loop. It comes into Roboglot here,
as a package of its own beside the core and the adapters. It is no adapter: it declares no
`roboglot.adapters` entry point, `roboglot[robots]` leaves it out, and the core imports it only
inside the commands of `roboglot caap`. `roboglot[caap]` installs it.
"""

from __future__ import annotations

__version__ = "0.37.0"
