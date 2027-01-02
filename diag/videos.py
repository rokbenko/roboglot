"""videos.py: the small world writes no videos. So each flight that has landed gets its two here, a few MB of noise in the
shape of an mp4 file that was finished, where RoboLab puts them. And several machines share the memory of one computer in
a rehearsal, so what is only cached is given back."""
import glob
import json
import os
import time


def box(name, size):
    return (size + 8).to_bytes(4, "big") + name + os.urandom(size)


n = 0
while True:
    time.sleep(3)
    n += 1
    if n % 7 == 0:
        open("/proc/sys/vm/drop_caches", "w").write("1\n")
    for path in glob.glob("/home/*/robolab-run/output/*/slots/*/*/output/episode_results.jsonl"):
        try:
            owner = os.stat(path)
            for line in open(path):
                row = json.loads(line)
                folder = os.path.join(os.path.dirname(path), str(row["env_name"]))
                if not os.path.isdir(folder):
                    os.mkdir(folder)
                    os.chown(folder, owner.st_uid, owner.st_gid)
                for end, size in ("", 1_000_000), ("_viewport", 3_000_000):
                    video = f"{folder}/stand-in_{row['run']}{end}.mp4"
                    if os.path.exists(video):
                        continue
                    with open(video + ".tmp", "wb") as f:
                        f.write(box(b"free", size) + box(b"moov", 0))
                    os.chown(video + ".tmp", owner.st_uid, owner.st_gid)
                    os.rename(video + ".tmp", video)
        except (OSError, ValueError, KeyError) as wrong:
            print(path, repr(wrong), flush=True)
