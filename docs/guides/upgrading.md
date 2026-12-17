# Upgrading from 0.34.0

0.35.0 is the first release under the name Roboglot, and nothing in it reads the earlier name:
not the command or the packages, not the folder in your home, the `.env` variables or the MCP
entry, and not the programs an earlier release put on a robot. This page is everything an
upgrade from 0.34.0 asks of you, in the order to do it: before you upgrade, on your computer,
and on each robot. Below, `OLD` stands for the earlier name, as you typed it to run the earlier
release.

> [!WARNING]
> **None of this has been tried on a real robot, under systemd, with BlueZ or on Hugging Face.**
> The steps for those are read from both releases' code. What the two releases say to each other
> over the network was run on a laptop, against fake bodies.

## Before you upgrade

Two things only the earlier release can undo, so do them while it is still installed.

1. **On each robot that runs the onboard service, run `OLD onboard uninstall`**, without
   `--purge`, which would delete the robot's keys. It stops, disables and removes its service,
   and puts back the BlueZ settings its wizard changed, unless somebody edited them since. This
   release knows neither that service nor that backup.
2. **Delete each Hugging Face endpoint the earlier release started,** with
   `OLD policy endpoint delete NAME` or on huggingface.co. This release lists such an endpoint
   as `gone`, and refuses to pause, resume, delete or run on it, while it stays on your account.

Removed the earlier release already? Then delete the endpoint on huggingface.co, and on the
robot stop the earlier service as [step 10](#stop-the-earlier-units) says. If
`/etc/bluetooth/main.conf.OLD-backup` is there and nobody edited `main.conf` since the wizard
did, these put the original back:

```bash
sudo install -m 0644 -o root -g root /etc/bluetooth/main.conf.OLD-backup /etc/bluetooth/main.conf
sudo rm /etc/bluetooth/main.conf.OLD-backup
sudo systemctl restart bluetooth
```

## On your computer

3. **Uninstall the earlier release,** the core and every adapter, with the tool that installed
   it, then install Roboglot as the [README](../../README.md#installation) says. Installing
   Roboglot removes nothing, and the `OLD` command goes on running the earlier release, on the
   earlier folder, for as long as it is installed.

   ```bash
   uv pip list | grep -i OLD        # what is left of the earlier release
   uv pip uninstall OLD             # and each OLD- package the line above listed
   uv tool uninstall OLD            # if you installed it as a tool
   ```

4. **Move the folder in your home** to `~/.roboglot`. On Windows, `~` is your user folder.

   ```bash
   mv ~/.OLD ~/.roboglot
   ```

   Your robots, the endpoint records, the robots' memory, the policy server's token and the
   page's token come with it, so a phone's shortcut to `roboglot ui` keeps working. Move it
   rather than copy it: the earlier command, still installed, would go on using a copy. If this
   release made `~/.roboglot` first, move what is inside into it. `cache/` held the simulators'
   downloads, and the simulators are gone, so it can be deleted.

5. **Rename the file of teams.** The earlier release kept your named groups of robots in a file
   of their own beside `robots.json`. Rename it to `teams.json`, and the key at its top to
   `teams`. Left as they were, they read as no teams, with no error.

6. **Rename each `.env` variable and shell export** from `OLD_` to `ROBOGLOT_`, the tokens for
   the Open Duck, the Jetson, the MOSS rover, the ToddlerBot and the policy server among them.
   `OLD_CACHE_DIR`, `OLD_LEROBOT_SIM_ASSETS`, `OLD_MICRODUCK_ASSETS`, `OLD_MUJOCO_BODY` and
   `OLD_MUJOCO_SHADOWS` went with the simulators: delete them. One renamed anyway is named on
   stderr each time Roboglot runs, as doing nothing. `ROBOGLOT_REGISTRY_DIR` and
   `ROBOGLOT_ONBOARD_DIR` are never taken from a `.env`, so export them in the shell.

7. **In your MCP client,** make the command `roboglot`, name the server's entry `roboglot`, and
   change any rule that names the entry. Task files are passed with `--glotfile` and
   `--lock-glotfile`, teams with `--team`, and the tool that loads a task file is
   `robot_load_glotfile` ([guides/mcp.md](mcp.md)).

8. **Begin each task file of your own with `glot:`,** in place of its earlier first key, and end
   its name in `.glot`. A task is read only from a file whose name ends in `.glot`, `.task` or
   `.brief`, by `roboglot run`, by the MCP tool and by the page alike. The page forgets which
   bundled task it had picked, so pick it again.

9. **An adapter, decision LLM or board of your own** registers under `roboglot.adapters`,
   `roboglot.decision_llms` or `roboglot.boards`.

> [!NOTE]
> Roboglot 0.37.0 removed the decision LLMs, so that group is read by 0.35.0 and 0.36.0 alone.

A log filter, a `journalctl -u` line or an editor's link to one of Roboglot's JSON Schemas needs
the new name too: the loggers, the units and four schemas' `$id`s carry it.

## On each robot

Every program an earlier release put on a robot was renamed, and its protocol with it. This
release refuses the earlier Open Duck bridge, Jetson host daemon, MOSS bridge and policy server,
and an AlohaMini's arm verbs on the earlier host. It drives the earlier ToddlerBot daemon without
a word. Replace every one.

### Stop the earlier units

10. **List the units** an earlier release or this one installed:

    ```bash
    systemctl list-unit-files '*duck-*' '*moss-bridge*' '*jetson-hostd*' '*-onboard*'
    ```

    Each whose name begins with `OLD` is the earlier release's. Stop and disable it, delete its
    file and reload, here for the Open Duck's bridge:

    ```bash
    sudo systemctl disable --now OLD-duck-bridge
    sudo rm /etc/systemd/system/OLD-duck-bridge.service
    sudo systemctl daemon-reload
    ```

    Left enabled, one starts at boot beside this release's unit and can take its port first. Its
    program in `/opt/OLD` can go too, and `/etc/OLD` once the next steps have the token you keep.

### The Open Duck Mini v2

11. **Move the bridge's token** to keep it, before you install:

    ```bash
    sudo mkdir -p /etc/roboglot
    sudo mv /etc/OLD/duck-bridge.token /etc/roboglot/duck-bridge.token
    ```

    Then run `bash install.sh` as [bridge/open_duck/README.md](../../bridge/open_duck/README.md)
    says. It installs both daemons to `/opt/roboglot` and both units, `roboglot-duck-bridge` and
    `roboglot-duck-camd`, and keeps a token it finds at `/etc/roboglot/duck-bridge.token` when
    the file is root's and one line of 64 hexadecimal digits, as the earlier installer wrote it.
    With no token there it writes a new one, and your computer needs that one. On your computer
    the token goes in `ROBOGLOT_DUCK_TOKEN`.

### The Jetson host daemon

12. **Install it** as [bridge/jetson/README.md](../../bridge/jetson/README.md#install) says. Its
    lines write a new token to `/etc/roboglot/jetson-hostd.token` whatever is there, so read the
    new one into `ROBOGLOT_HOST_TOKEN` on your computer, as the README does. The daemon's state
    folder is new and empty, so on its first start ultralytics downloads `yolov8n.pt` again, and
    `/var/lib/OLD-jetson-hostd` can be deleted.

### The MOSS rover

> [!NOTE]
> Roboglot 0.36.0 removed the MOSS adapter, so this step only applies to an upgrade to 0.35.0.

13. **Install the bridge** as
    [bridge/moss/README.md](https://github.com/rokbenko/roboglot/blob/v0.35.0/bridge/moss/README.md)
    says, once the earlier unit is stopped: the README's last line starts the new one, which
    cannot take port 9876 while the earlier bridge holds it. Its lines write a new token to
    `/etc/roboglot/moss-bridge.token`, so read the new one into `ROBOGLOT_MOSS_TOKEN` on your
    computer.

### The ToddlerBot

14. **Start `roboglot_toddlerbot_bridge.py`** in place of the earlier daemon, as
    [bridge/toddlerbot/README.md](../../bridge/toddlerbot/README.md) says, and drop `--sim`,
    which it no longer takes. Give it its token with `--token-file FILE`, or rename the variable
    to `ROBOGLOT_TODDLERBOT_TOKEN`, on the robot and on your computer. Started by a script that
    still sets only `OLD_TODDLERBOT_TOKEN`, it listens on 127.0.0.1 with no token at all and
    answers anyone who reaches it.

### The AlohaMini

15. **Run `roboglot_alohamini_host.py`** in place of the earlier host wrapper, as
    [bridge/alohamini/README.md](../../bridge/alohamini/README.md) says.

### A robot with a passport

16. **After step 1, move the robot's home folder,** then install this release and run its
    wizard:

    ```bash
    mv ~/.OLD ~/.roboglot
    uv tool uninstall OLD
    uv tool install "roboglot[onboard]"
    roboglot onboard
    ```

    On JetPack 6 the third line is `uv tool install --python 3.12 "roboglot[onboard]"`. The
    wizard finds the robot's file, its key, your sealed owner key and the robots it trusts where
    it looks for them, asks for your passphrase if the passport needs signing, and installs
    `roboglot-onboard.service`. Without the move it makes new keys, and the robot is a stranger
    to every robot that met it.

### The policy server

17. **Run this release at both ends,** on the machine that serves the policy and on the arm's.
    An endpoint on Hugging Face is started again with `roboglot policy endpoint up`
    ([guides/policies.md](policies.md#on-a-hugging-face-endpoint)).

## What you may meet halfway

- **A 401 that says the far end `refused the token`,** from the MOSS bridge, the Jetson host
  daemon or the policy server, and tells you to pass another. The far end still runs the earlier
  release, and the token may well be right: the two releases send it under different header
  names. Replace the program there.
- **Error 3 from the Open Duck's bridge,** naming two protocols, one of them
  `roboglot-open-duck-bridge`: one end runs the earlier release.
- **An AlohaMini that refuses `move_joints`, `gripper` and `home_arms`** with
  `run Roboglot's own host wrapper on the robot instead`. The robot runs the earlier wrapper, and
  its arms do have torque, but it reports them under the earlier name, which this release does
  not read. Step 15 replaces it.
- **An endpoint `gone` from `roboglot policy endpoint list`** while it is still on huggingface.co:
  the earlier release started it. Delete it there, and
  `roboglot policy endpoint delete NAME --forget` forgets this machine's record of it.
- **No teams,** after the folder moved: step 5.
- **`glot: Field required`** from `roboglot validate` or a run: step 8.

## What did not change

Robot Passport. A robot on this release and one on 0.34.0 meet, read each other's passports and
talk, and the Bluetooth UUIDs and the LAN record are the ones they were. Keys, sealed
owner keys and passports from 0.34.0 load and verify, so nothing needs signing again for the
name. `roboglot discover` does not find a robot that an earlier release's `announce` advertises,
nor the other way round.
