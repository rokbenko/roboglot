"""Flying the benchmark: one headless session per episode, Claude Code's or our own, and the record
of each.

The console script `roboglot-robolab` (`cli.py`) runs episodes, keeps the ledger, measures the times
the leaderboard's form asks for and packs what is sent.

**An engine** is a process that runs episodes and serves the far end: RoboLab under
`bridge/robolab/run.py`, or `farend/world.py`, the fake. Both take the same flags and both say they
are ready the same way:

    --port P --ready-file F --task T --num-runs N --run-index-offset K --output-dir D
    --action-space joint|abs_ik --init-pose-noise X [YAW_DEG] --seed S --farend-log L

`F` appears, whole, once the port listens: `{"port": P, "pid": N}`. `D/episode_results.jsonl` gets
one row per finished episode, in RoboLab's own keys (`env_name`, `episode`, `success`,
`episode_step`, `instruction`, ...), which is where a verdict is read and nowhere else. An engine
started again on the same `D` skips the runs that have a row, as RoboLab does.

**An episode** is one session: the runner watches the far end's `status` for a new episode, starts
`claude -p` with exactly one MCP server, `roboglot serve-mcp --robot robolab:sim --address
127.0.0.1:P/N` for the engine's episode N, and keeps the stream as the record. A pilot that stops
while its episode runs on is told so in the same session, and when the session ends with the episode
still running, the runner connects as the pilot and says `end`. Nobody flies an episode twice.

**Where what is:**

- `cli.py`: the commands and their flags.
- `experiment.py`: the folder of one experiment, what is frozen in it, the draw of its tasks, its
  lock, and the hash of the code that flies.
- `ledger.py`: what was flown, a line for each thing that happened.
- `runner.py`: the slots, and what each way a flight can end means for its episode.
- `pilot.py`: one session, its command line, its environment and its process.
- `chat.py`: the session's own program where the LLM is not Claude: the loop between a Chat
  Completions API and the robot's server.
- `llms.py`: which LLMs those are, and how each of them is asked.
- `pointing.py`: how an LLM names a spot in a picture, and how the robot's server does.
- `stream.py`: what a session says. Its record, what it came to, whether it may fly, why it ended.
- `engine.py`, `far.py`, `rows.py`: an engine's process, its far end's wire, and RoboLab's rows.
- `kept.py`, `keeper.py`: how nothing that is started here outlives the runner.
- `join.py`: how a run that was flown in parts, on several computers, becomes one.
- `status.py`, `timing.py`, `compare.py`, `pack.py`, `probe.py`: the other commands, and
  `figures.py`: their sums.
"""
