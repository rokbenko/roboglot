"""Flying the benchmark: one headless Claude Code session per episode, and the record of each.

THE CONTRACT (lane D builds this). The console script `roboglot-robolab` (`cli.py`) runs episodes,
keeps the ledger, measures the times the leaderboard's form asks for and packs what is sent.

**An engine** is a process that runs episodes and serves the far end: RoboLab under
`bridge/robolab/run.py`, or `farend/world.py`, the fake. Both take the same flags and both say they
are ready the same way:

    --port P --ready-file F --task T --num-runs N --run-index-offset K --output-dir D
    --action-space abs_ik|joint --init-pose-noise X [YAW_DEG] --seed S --farend-log L

`F` appears, whole, once the port listens: `{"port": P, "pid": N}`. `D/episode_results.jsonl` gets
one row per finished episode, in RoboLab's own keys (`env_name`, `episode`, `success`,
`episode_step`, `instruction`, ...), which is where a verdict is read and nowhere else. An engine
started again on the same `D` skips the runs that have a row, as RoboLab does.

**An episode** is one session: the runner watches the far end's `status` for a new episode, starts
`claude -p` with exactly one MCP server, `roboglot serve-mcp --robot robolab:sim --address
127.0.0.1:P`, keeps the stream as the record, and when the session ends with the episode still
running, connects as the pilot and says `end`. Nobody flies an episode twice.
"""
