"""user_data.py FOLDER PUBLIC_KEY_FILE: the first steps of the rented machine, as cloud-init reads them, with the stand-ins in it."""
import base64
import json
import sys
from pathlib import Path

folder, key = Path(sys.argv[1]), Path(sys.argv[2]).read_text().strip()
names = ["nvidia-smi", "docker", "git", "service.py", "plan.json", "service.unit", "rehearsal.env"]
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
        "touch /run/mismatch /var/lib/no-pictures",
        "[ -x /usr/bin/git ] && echo 'git is in the image' > /root/notes || echo 'NO git in the image' > /root/notes",
        "install -m 755 /opt/standins/nvidia-smi /opt/standins/docker /usr/local/bin/",
        # an upgraded driver that is loaded anew works without a restart
        "printf '%s\\n' '#!/bin/sh' '[ \"$1\" != nvidia ] || rm -f /run/mismatch' 'exec /sbin/modprobe \"$@\"' > /usr/local/sbin/modprobe",
        "chmod 755 /usr/local/sbin/modprobe",
        "install -m 644 /opt/standins/service.unit /etc/systemd/system/standin.service",
        "install -m 644 /opt/standins/rehearsal.env /etc/roboglot-rehearsal.env",
        "systemctl daemon-reload && systemctl enable --now standin.service",
    ],
}
print("#cloud-config\n" + json.dumps(told))
