"""claude_standin.py FLAGS...: Claude Code as the tests stand in for it, with a subscription behind it that has limits.
/var/lib/limits.json says how they stand, such as {"share": 1, "resets": 1798812000, "how": "wait"}: with "wait" a session
waits inside itself, as Claude Code's own watchdog does, and with "limit" it ends on it. No LLM is asked anything."""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.home() / "robolab-run/roboglot/tests"))
import robolab_fake_claude as fake  # noqa: E402

ASK = "Reply with the one word: ready. Call no tool."
TOLD = Path("/var/lib/limits.json")
STEPS = [
    ["call", "robot_observe", {}],
    ["maybe"],
    ["call", "robot_assess_task", {"verdict": "feasible", "reason": "It lies in reach and is narrower than the hand."}],
    ["maybe"],
    ["call", "robot_run_verbs", {"steps": [{"verb": "move_tool", "params": {"z": 0.3}}, {"verb": "observe"}]}],
    ["maybe"],
    ["call", "robot_run_verb", {"verb": "wait", "params": {"seconds": 2}}],
    ["maybe"],
]
usual = fake.Events.limits


def limits():
    """How the subscription stands now, or nothing where its limit has been reset since."""
    try:
        said = json.loads(TOLD.read_text())
    except (OSError, ValueError):
        return {}
    return said if said["resets"] > time.time() else {}


def said_with_it(self, windows, *, overage=False, status="allowed", resets=None):
    return usual(self, windows, overage=overage, status=status, resets=resets or limits().get("resets"))


class Claude(fake.Claude):
    def __init__(self, script, said, prompt, streams):
        super().__init__(script, said, prompt, streams)
        folder = Path("/tmp/claude-standin") / self.session
        folder.mkdir(parents=True, exist_ok=True)
        self.script = folder / "script.json"
        now = limits()
        plan = {"windows": {"five_hour": now.get("share", 0.2), "seven_day": 0.3}}
        plan["steps"] = [["maybe"]] if prompt == ASK else STEPS
        self.script.write_text(json.dumps({"sessions": {prompt: plan}}))

    def _maybe(self):
        if "right" not in os.environ.get("CLAUDE_CODE_OAUTH_TOKEN", ""):
            words = "API Error: 401 Invalid bearer token"
            self.say(self.events.failed("authentication_failed", words))
            self.say(self.events.broke(401, words))
            return 1
        if os.path.exists("/var/lib/slow"):
            self._think(8)
        now = limits()
        if now.get("share", 0) < 1:
            return None
        left = now["resets"] - time.time()
        if now["how"] == "wait":
            self._wait(left)
            return None
        return self._limit(left)


fake.Events.limits = said_with_it
fake.Claude = Claude
sys.exit(fake.claude(["--script", "/tmp/claude-standin.json", *sys.argv[1:]]))
