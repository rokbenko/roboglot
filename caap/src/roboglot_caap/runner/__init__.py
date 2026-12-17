"""Where a program an LLM wrote is run: `sandbox`, the static check that reads it before anything
runs, and `policy_host`, which runs it in a child process of its own and answers its skill calls.

It imports nothing: the child imports this package each time it starts, once per episode, and
starts the faster for it."""
