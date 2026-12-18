"""roboglot-caap: Python programs that drive an SO-101 arm through Roboglot's real backend, with
CaaP's skills, planner and sandbox, and a dry run before the arm.

CaaP (https://github.com/rokbenko/caap) had an LLM write one Python program for a task on an
SO-101, and the program then ran on the arm with no LLM in the loop. It comes into Roboglot here,
as a package of its own beside the core and the adapters. It is no adapter: it declares no
`roboglot.adapters` entry point, and `roboglot[robots]` leaves it out. The core imports it only
inside the commands of `roboglot caap`, and the arm's package only to serve programs, with
`roboglot policy serve --policy program:PATH`. `roboglot[caap]` installs it.
"""

from __future__ import annotations

# first, before any other part of the package loads, so that the digest of its source this takes
# (`hashing.LOADED`) is of the code a process goes on to load, unless the source changes on disk
from roboglot_caap import hashing as hashing

__version__ = "0.37.0"
