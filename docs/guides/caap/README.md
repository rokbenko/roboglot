# CaaP in Roboglot

[CaaP](https://github.com/rokbenko/caap) had an LLM write one Python program for a task on an
SO-101 arm. A test bench tried the program, and the file that passed then ran on the arm with no
LLM in the loop. It is coming into Roboglot as `roboglot-caap`, a package of its own beside the
core and the adapters, a part at a time.

## What has come over

The package itself, and the install that brings it: `roboglot[caap]` installs `roboglot-caap` with
its test bench, MuJoCo, and `uv sync` in a checkout installs both for the suite. Nothing in it runs
yet, and it adds no command.

## What it is not

- **No robot adapter.** It declares no `roboglot.adapters` entry point, so
  `roboglot list-adapters` never shows it and no `--robot` names it, and `roboglot[robots]` leaves
  it out.
- **Nothing the core needs.** The core never imports it, and an install without it is the
  Roboglot it was.
- **The bench is no backend.** MuJoCo is an extra of `roboglot-caap` alone, for trying a program
  before an arm runs it. It never becomes a `--robot` backend, and the arm's own package has no
  simulator extra.
