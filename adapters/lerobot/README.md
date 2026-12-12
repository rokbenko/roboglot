# roboglot-lerobot

The [LeRobot](https://github.com/huggingface/lerobot) SO-101 arm adapter for
[Roboglot](https://github.com/rokbenko/roboglot). Install it through Roboglot rather than directly:

```bash
uv pip install "roboglot[lerobot]"       # the mock, and the real arm through LeRobot on Python 3.12 or 3.13
uv pip install "roboglot[lerobot-vla]"   # the policy server: LeRobot, torch and transformers, on the same two
```

LeRobot has no build for Python 3.11, or for 3.14 and newer. There both installs succeed and bring
the adapter with its mock, and `roboglot doctor` says which Python the real arm needs.

<!-- generated: arm-history, by scripts/hardware_docs.py from ARM_BENCH in roboglot/adapters/catalogue.py. Change a row there and run the script, not this block. -->

An SO-101 has run Roboglot on 8 days on record: 2026-09-15 on 0.9.0, 2026-09-23 on 0.12.0,
2026-11-04 on 0.31.1, 2026-11-06 on 0.31.3, 2026-11-10 on 0.33.0 and 0.34.0, and 2026-11-11,
2026-11-13 and 2026-11-14 on 0.34.0. LeRobot was 0.6.1 under Roboglot 0.9.0 to 0.33.0 and 0.7.0
under Roboglot 0.34.0. The runs of 21
[examples](https://github.com/rokbenko/roboglot/blob/main/docs/examples/lerobot/README.md) on
those days have a log.

<!-- end generated: arm-history -->

Every LeRobot name this adapter relies on is read from upstream source at a pinned commit and listed
in `upstream_api.py`, now LeRobot 0.7.0's.

`roboglot policy serve` runs a learned policy for the arm, an ACT, SmolVLA, pi05, pi0, X-VLA or GR00T
N1.7 checkpoint, in a process of its own and never beside the serial bus, and `--policy-url` hands
it the arm's `pick` and `manipulate`. No policy has driven an arm through it yet:
[docs/guides/policies.md](https://github.com/rokbenko/roboglot/blob/main/docs/guides/policies.md).

What it does, what it refuses and why:
[docs/adapters/lerobot/README.md](https://github.com/rokbenko/roboglot/blob/main/docs/adapters/lerobot/README.md).
