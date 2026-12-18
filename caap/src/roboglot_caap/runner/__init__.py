"""Where a program an LLM wrote is run: `sandbox`, the static check that reads it before anything
runs, `policy_host`, which runs it in a child process of its own and answers its skill calls,
`program`, the runner that makes it a policy on Roboglot's policy loop, and `barrier`, where its
skills' goals become that loop's chunks.

It imports nothing: the child imports this package each time it starts, once per episode, and
starts the faster for it."""
