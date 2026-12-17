# roboglot-caap

Programs an LLM writes for a robot arm, tried in a test bench and then run with no LLM calls, as a
package of [Roboglot](https://github.com/rokbenko/roboglot). It is coming over from
[CaaP](https://github.com/rokbenko/caap), which did this for an SO-101 arm, a part at a time.

It is no robot adapter. It adds no robot to `--robot` and no command, and Roboglot's core never
imports it. Install it through Roboglot, which brings its test bench, MuJoCo, with it:

```bash
uv pip install "roboglot[caap]"
```

What has come over so far, and what has not:
[docs/guides/caap/README.md](https://github.com/rokbenko/roboglot/blob/main/docs/guides/caap/README.md).
