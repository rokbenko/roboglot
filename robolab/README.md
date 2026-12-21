# roboglot-robolab

The simulated DROID Franka of NVIDIA's [RoboLab-120](https://github.com/NVLabs/RoboLab) as a
[Roboglot](https://github.com/rokbenko/roboglot) robot, and the runner that flies the benchmark on
it: an LLM drives a handful of thin tools one step at a time, through Roboglot's MCP server.

It is a benchmark's robot and none of the robots Roboglot publishes. It starts no simulator and
brings none: RoboLab is installed on its own, on Linux with an NVIDIA RTX card, and Roboglot speaks
to it over loopback. `robolab:mock` is the same connection to a small tabletop world of this
package's own, with no simulator and no GPU.

**No run on RoboLab's simulator has been made with it yet.** Install it through Roboglot:

```bash
uv pip install "roboglot[robolab]"
```

How it is put together, and how to run it:
[docs/guides/robolab/README.md](https://github.com/rokbenko/roboglot/blob/main/docs/guides/robolab/README.md).
