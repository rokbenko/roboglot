"""user_data.py FOLDER PUBLIC_KEY_FILE: the first steps of a rented machine, as cloud-init reads them, with the stand-ins in it."""
import base64
import json
import sys
from pathlib import Path

folder, key = Path(sys.argv[1]), Path(sys.argv[2]).read_text().strip()
names = ["nvidia-smi", "nvidia-ctk", "docker", "git-standin", "service.py", "plan.json", "service.unit", "rehearsal.env",
         "tasks.txt", "claude_standin.py", "videos.py"]
told = {
    "disable_root": False,
    "ssh_pwauth": False,
    "users": [{"name": "root", "ssh_authorized_keys": [key]}],
    "write_files": [
        {
            "path": f"/opt/standins/{name}",
            "encoding": "b64",
            "content": base64.b64encode((folder / name).read_bytes()).decode(),
            "permissions": "0755",
        }
        for name in names
    ],
    "runcmd": [
        "touch /run/mismatch",
        "install -m 755 /opt/standins/nvidia-smi /opt/standins/nvidia-ctk /opt/standins/docker /usr/local/bin/",
        # an upgraded driver that is loaded anew works without a restart
        "printf '%s\\n' '#!/bin/sh' '[ \"$1\" != nvidia ] || rm -f /run/mismatch' 'exec /sbin/modprobe \"$@\"' > /usr/local/sbin/modprobe",
        "chmod 755 /usr/local/sbin/modprobe",
        "install -m 644 /opt/standins/service.unit /etc/systemd/system/standin.service",
        "install -m 644 /opt/standins/rehearsal.env /etc/roboglot-rehearsal.env",
        "printf '%s\\n' '[Service]' 'ExecStart=/usr/bin/python3 /opt/standins/videos.py' 'Restart=always' '[Install]' 'WantedBy=multi-user.target' > /etc/systemd/system/videos.service",
        "systemctl daemon-reload && systemctl enable --now standin.service videos.service",
    ],
}
print("#cloud-config\n" + json.dumps(told))
