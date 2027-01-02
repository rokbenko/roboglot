"""service.py PORT PLAN: a stand-in for the LLM's service, for rehearsals. It answers the Nth answer of a
conversation with the Nth step of PLAN: a list of calls [[TOOL, {..}], ..], or words, which end the turn."""

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PLAN = json.load(open(sys.argv[2], encoding="utf-8"))
LLMS = ("moonshotai/Kimi-K3.1-Pro", "nvidia/Nemotron-3.5-Super-VL")
# where the discs are in the picture that `probe` shows, which is 1280 by 720
MARKS = {"red": (1130, 610), "green": (860, 420), "blue": (1010, 140), "black": (330, 560)}


BUSY = "/var/lib/busy"  # how many more requests are refused, as Nebius refused them on 29 December 2026
LOCK = threading.Lock()


def busy():
    with LOCK:
        left = int(open(BUSY).read() or 0) if os.path.exists(BUSY) else 0
        if left > 0:
            open(BUSY, "w").write(str(left - 1))
        return left > 0


def spots(said):
    """The discs, counted as the first words of the conversation ask for it."""
    small = "thousandths" in json.dumps([one for one in said if one["role"] == "system"])
    wide, high = (1280 / 1000, 720 / 1000) if small else (1, 1)
    print("asked for the discs, in", "thousandths" if small else "pixels", flush=True)
    return [{"colour": c, "u": round(u / wide), "v": round(v / high)} for c, (u, v) in MARKS.items()]


class Service(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        data = json.dumps({"object": "list", "data": [{"id": one} for one in LLMS]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if os.path.exists("/var/lib/slow"):
            time.sleep(float(open("/var/lib/slow").read().strip() or 6))
        taken = open("/var/lib/key").read().strip() if os.path.exists("/var/lib/key") else "right"
        if taken not in (self.headers["Authorization"] or ""):
            print("a wrong key", flush=True)
            data = json.dumps({"detail": "Couldn't authenticate you by the provided API key"}).encode()
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if busy():
            print("busy", flush=True)
            words = "System is overloaded"
            data = json.dumps({"error": {"type": "server_error", "message": words}, "detail": words}).encode()
            self.send_response(529)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        said = asked["messages"]
        number = sum(one["role"] == "assistant" for one in said)
        pictures = sum(
            part["type"] == "image_url"
            for one in said
            if isinstance(one["content"], list)
            for part in one["content"]
        )
        first = next(one["content"] for one in said if one["role"] == "user")
        marks = "point" in [one["function"]["name"] for one in asked.get("tools") or []]
        # in flights alone: the probe would end over it, and what happens in one is tried here
        if pictures and not marks and os.path.exists("/var/lib/no-pictures"):
            print(f"answer {number}: {pictures} pictures, and they are turned down", flush=True)
            data = json.dumps({"error": {"message": "Failed to load the input", "code": 400}}).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        step = PLAN[min(number, len(PLAN) - 1)]
        if "Reply with the one word" in str(first):
            step = "ready"
        if marks:
            step = [["point", {"spots": spots(said)}]]
        calls = [] if isinstance(step, str) else step
        message = {
            "role": "assistant",
            "content": step if isinstance(step, str) else None,
            "reasoning_content": f"Step {number}.",
            "tool_calls": [
                {
                    "id": f"chatcmpl-tool-{number}-{n}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(given)},
                }
                for n, (name, given) in enumerate(calls)
            ],
        }
        size, wrote = len(json.dumps(said)) // 4 if not pictures else 9000 + 900 * pictures, 120
        if os.path.exists("/var/lib/dear"):  # a flight costs over a dollar then
            size, wrote = 150_000, 10_000
        body = {
            "id": f"chatcmpl-{id(self)}-{number}",
            "object": "chat.completion",
            "model": asked["model"],
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if calls else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": size,
                "completion_tokens": wrote,
                "total_tokens": size + wrote,
                "prompt_tokens_details": {"cached_tokens": size // 2},
            },
        }
        print(f"{asked['model']}, answer {number}: {len(said)} messages, {pictures} pictures, "
              f"key {'given' if self.headers['Authorization'].startswith('Bearer ') else 'missing'}",
              flush=True)
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass


ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Service).serve_forever()
