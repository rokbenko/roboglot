# roboglot-caap

Python programs that drive an SO-101 arm through Roboglot's real backend, with CaaP's skills,
planner and sandbox, and a dry run before the arm, as a package of
[Roboglot](https://github.com/rokbenko/roboglot). It is coming over from
[CaaP](https://github.com/rokbenko/caap) a part at a time.

It is no robot adapter. It adds no robot to `--robot`, and Roboglot's core imports it only inside
the commands of `roboglot caap`: so far `roboglot caap cell`, an arm's cell, and
`roboglot caap check`, which plays a program on the cell before the arm and records its pass. A
pass holds for the roboglot-caap that played it, and for the roboglot-lerobot and LeRobot
installed with it, so a program is checked again after an update of any of them.

The arm's package, `roboglot-lerobot`, imports it only to serve the programs that passed, with
`roboglot policy serve --policy program:PATH --robot NAME`. Install it through Roboglot:

```bash
uv pip install "roboglot[caap]"
```

What has come over so far:
[docs/guides/caap/README.md](https://github.com/rokbenko/roboglot/blob/main/docs/guides/caap/README.md).
