"""The table a dry run's arm works over: the items on it, a bowl or none, and the wrist camera.

A world is built from a `Scene` and never from a task's constants: items, each a cube of a size
at a place, which the jaws can hold; a bowl or none; how the wrist camera finds an item
(`Sight`), or nothing; where the arm starts; and what judges the task, or nobody. CaaP's cube task
is one scene (`roboglot_caap.so101.dryrun.cube`). A scene built from the arm's cell, an item of the
cell's size at each spot the cell names and a bowl where it names one, is another, and comes with
the cell.

The world steps in the follower's servo steps, 20 ms by default, whenever its clock is slept on
(`roboglot_caap.so101.dryrun.clock`), and a step is CaaP's simulator's control tick
(caap/backend_sim.py 298-330 at 733c0ba) in its order: the servo moves the joints, a held item
moves with the jaws, the grasp rule takes hold or lets go, and the camera notes a fresh arrival
at the look pose. Each reads the joints as the follower reads them.

What it keeps of CaaP's simulator, each with its numbers in `Grasp` and `Sight`:

- **The attach rule** (lines 378-397). The gripper closing, with the jaws already within 0.03 rad
  of where they stop on an item, takes hold of it when its centre is within 8 mm of the jaws'
  pocket across the jaws and 10 mm along them, turned within 25 degrees of the jaws (a cube looks
  the same every 90). Opening past those 0.03 rad lets go. Where the jaws stop on an item is
  CaaP's search for the jaw angle that stands them its width and half a millimetre apart (233-256),
  on the chain's jaw gap.
- **The carry** (397-419). A held item is centred and squared in the jaws, keeps its offset along
  the approach axis, and goes where the gripper goes.
- **What is held** (427-428). An item is held while the jaws have it and the gripper reads more
  than 0.05 rad above the low end of its range. An item thinner than about 6 mm stops the jaws
  below that, and the rule never calls it held.
- **Detection** (441-487). Within 3 degrees of the look pose, an item resting in sight is
  projected through the camera at the reading plus the look jitter, given pixel noise, and found
  again from the camera where the look pose puts it, on the plane of the item's centre, with the
  episode's bias added, and its heading with the jitter of the wrist's roll and noise of its own.
  Every random number is drawn from the scene's generator in CaaP's order: five jitter values on
  each fresh arrival at the look pose, checked every step, then two for the pixel and one for the
  heading per detection, the second pair only once the projection succeeds and the third only
  once the pixel lies 10 px inside the picture.
- **The cube in the bowl** (430-438): its centre inside the bowl's inner walls and lower than
  their top.

What it leaves out:

- **The fall.** In CaaP's simulator an item let go of was a free body again, thrown at the speed
  the carry gave it, clipped to 1 m/s along each axis and with no spin (416-425), and MuJoCo's
  contacts decided where it came to rest: on the table, on the bowl's floor, or, coming down on a
  wall, whichever way it tipped, bouncing as it went, and sunk 0.1 mm into what it lay on. Here an
  item let go of falls straight down at once, flat and keeping its heading: onto the bowl's floor
  when its footprint lies inside the inner walls, onto the table when its footprint is clear of the
  bowl, and onto the wall when it overlaps one, where it stays, outside the bowl, because no rule
  can say which way MuJoCo would have tipped it (a note says so). One let go of inside a wall is
  lifted onto it, since nothing stops a held item passing through a wall. Let go of on the move, it
  falls straight down all the same, and where CaaP's throw would have brought it down on something
  else, a note says so: thrown at the speed the carry gave it over its last step (20 ms here, where
  CaaP's carry stepped every 2 ms), clipped as CaaP clipped it, under MuJoCo's gravity, and judged
  where its footprint would be when its bottom came down past the walls' top, before which it
  touches nothing. So a program that lets go on the move can pass here and fail in CaaP's
  simulator, or the other way round. The seed program reaches none of this on its four placements:
  it lets go of the cube moving at 0.15 mm/s, the arm at rest, with the jaws' tip 7 cm above the
  table over the bowl's centre, its footprint well inside the walls, and where a grasp failed the
  cube never left the table.
- **Contact.** The arm touches nothing, itself included, and items never touch each other. CaaP's
  arm never touched the table, the bowl or the cube either (line 38), but near the base CaaP's
  simulator stopped poses where the wrist camera's mount meets the shoulder and the upper arm,
  up to 92 mm short of where they were sent, and here the arm goes there.
- **A picture.** The camera finds items by the calculation above, and nothing is drawn.
- **The servo's physics.** The joints read where CaaP's servo puts them, and CaaP's readings were
  MuJoCo's joints driven by it: on a 30 mm cube the jaws read 19.02 here where CaaP's records
  read 18.85 to 18.87, and closed on nothing 0.0 where they read 1.05 to 1.06.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from roboglot_caap.so101 import chain
from roboglot_caap.so101.dryrun.follower import SimulatedFollower
from roboglot_caap.so101.kinematics import JointMap, Kinematics
from roboglot_caap.so101.senses import Reading
from roboglot_caap.so101.types import JOINTS, Detection
from roboglot_lerobot.follower import GRIPPER

HAIR = 1e-9
"""How far short of a whole step a time may read and still be on it: the arm's clock is a sum of
floats, and 0.1 added three times is a hair past 0.3 and added seven times a hair short of 0.7."""

SQUARE = np.diag([1.0, -1.0, -1.0])
"""How a held item sits in the jaws, turned to the gripper's frame (backend_sim.py 403)."""

JAW_SEARCH_TOP_RAD = 1.0
"""The top of CaaP's search for where the jaws stop on an item (backend_sim.py 248): the jaws
stand 85 mm apart there, and an item wider than that less `JAW_CLEARANCE_M` is refused."""
JAW_CLEARANCE_M = 0.0005
"""How much wider than the item the jaws stand where they stop on it (backend_sim.py 249)."""
JAW_SEARCH_STEPS = 50
"""Halvings in that search (backend_sim.py 250)."""

BOWL_WALL_M = 0.008
"""CaaP's bowl's wall thickness (backend_sim.py 179)."""
BOWL_FLOOR_M = 0.006
"""CaaP's bowl's floor thickness (backend_sim.py 179): an item in the bowl rests this high."""

GRAVITY_MS2 = 9.81
"""MuJoCo's gravity, metres a second squared: CaaP's arm description (assets/so101/so101.xml 2)
and simulator set no other."""
THROW_MS = 1.0
"""The most an item let go of is thrown at along each axis, metres a second (backend_sim.py 425)."""


@dataclass(frozen=True)
class Item:
    """Something on the table the jaws can hold: a cube `size_m` on a side, resting with its
    centre over `xy` (metres, base frame) and turned `yaw_deg` about the vertical."""

    name: str
    size_m: float
    xy: tuple[float, float]
    yaw_deg: float = 0.0


@dataclass(frozen=True)
class Bowl:
    """A bowl on the table: square, `inner_m` across inside its walls, centred on `xy`, with walls
    `wall_h_m` high and CaaP's wall and floor thickness unless a scene says other."""

    xy: tuple[float, float]
    inner_m: tuple[float, float]
    wall_h_m: float
    wall_m: float = BOWL_WALL_M
    floor_m: float = BOWL_FLOOR_M

    def under(self, xy: tuple[float, float], reach_m: float) -> str:
        """What a footprint reaching `reach_m` either way from `xy` comes down on: the "bowl"
        wholly inside the walls, a "wall" it overlaps (backend_sim.py 179-185, where the walls at
        either end in x close the corners), or the "table" clear of the bowl."""
        dx, dy = abs(xy[0] - self.xy[0]), abs(xy[1] - self.xy[1])
        hx, hy = self.inner_m[0] / 2.0, self.inner_m[1] / 2.0
        if dx + reach_m <= hx and dy + reach_m <= hy:
            return "bowl"
        if dx - reach_m < hx + self.wall_m and dy - reach_m < hy + self.wall_m:
            return "wall"
        return "table"


@dataclass(frozen=True)
class Grasp:
    """CaaP's attach rule's numbers: config/so101.yaml's `sim.attach_*` (backend_sim.py 89-91),
    and the margins of `_update_grasp` and `is_holding` (391-394, 428), in radians of the
    gripper joint."""

    across_m: float = 0.008
    along_m: float = 0.010
    yaw_deg: float = 25.0
    near_rad: float = 0.03
    closing_rad: float = 1e-4
    held_rad: float = 0.05


@dataclass(frozen=True)
class Sight:
    """How the wrist camera finds an item: CaaP's simulator's detection (backend_sim.py 441-487).

    It sees only with every arm joint within `tol_deg` of `look` (six values, `JOINTS` order),
    and only an item resting inside `seen` (x from, x to, y from, y to) widened by `margin_m`.
    `noise_seed` seeds the generator every look jitter and noise is drawn from, and `bias_m` is
    the error every detection of the episode shares. The rest are CaaP's: `pixel_px`, `jitter_deg`
    and `yaw_noise_deg` the spread of each draw, `image` the picture's width and height, `edge_px`
    how far inside it the pixel has to be, and `conf` what a detection says of itself. The field
    of view is the chain's camera's (`chain.CAMERA_FOVY_DEG`)."""

    look: tuple[float, ...]
    noise_seed: int | None
    bias_m: tuple[float, float]
    seen: tuple[float, float, float, float]
    margin_m: float = 0.03
    tol_deg: float = 3.0
    pixel_px: float = 2.0
    jitter_deg: float = 1.0
    yaw_noise_deg: float = 1.0
    image: tuple[int, int] = (640, 480)
    edge_px: float = 10.0
    conf: float = 0.95


Judge = Callable[["World"], tuple[bool, dict[str, Any]]]
"""What says whether a world ended with its task done, and the facts it read: CaaP's judge for the
cube task. A scene with none is one only a person can judge, at the arm."""


@dataclass(frozen=True)
class Scene:
    """What a world is built from: its `items` (the first is the one a detection finds), where
    the arm `start`s (six values, `JOINTS` order), its `bowl` and `sight` or none, CaaP's
    `grasp` rule, its `judge` or none, and what a record calls it (`placement`, and the `seed`
    it was drawn from where it was drawn)."""

    items: tuple[Item, ...]
    start: tuple[float, ...]
    bowl: Bowl | None = None
    sight: Sight | None = None
    grasp: Grasp = field(default_factory=Grasp)
    judge: Judge | None = None
    placement: str = ""
    seed: int | None = None

    def __post_init__(self) -> None:
        if not self.items:
            raise ValueError("a scene needs an item for the jaws to hold")
        if len(self.start) != len(JOINTS):
            raise ValueError(f"the arm's start is {len(JOINTS)} values, {', '.join(JOINTS)}")
        if len({item.name for item in self.items}) != len(self.items):
            raise ValueError("two items of a scene have the same name")
        widest = chain.jaw_gap(JAW_SEARCH_TOP_RAD) - JAW_CLEARANCE_M
        for item in self.items:
            if not (math.isfinite(item.size_m) and 0 < item.size_m <= widest):
                raise ValueError(
                    f"{item.name} is {item.size_m!r} m across, and the jaws hold an item above 0 "
                    f"and at most {widest * 1000:.1f} mm across"
                )


def wrap90(angle_deg: float) -> float:
    """An angle in [-45, 45): a cube looks the same every 90 degrees (backend_sim.py 64-66)."""
    return (angle_deg + 45.0) % 90.0 - 45.0


def uniform(rng: np.random.Generator, low: float, high: float, n: int) -> list[float]:
    """`rng.uniform(low, high, size=n)` as numpy rounds it on x86-64, where CaaP drew: `low +
    (high - low) * u` for each of the generator's next `n` doubles, rounded after each step.
    numpy's C can fuse the multiply and the add into one rounding, and on macOS's arm64 runners
    it does: a placement drawn there came out a last bit away from CaaP's. Python never fuses, so
    every platform draws what CaaP drew. `normal(0.0, s)` needs no such care: numpy adds its mean
    last, and an added zero rounds the same either way."""
    span = high - low
    return [low + span * float(u) for u in rng.random(n)]


def yaw_rotation(yaw_rad: float) -> np.ndarray:
    """The rotation of an item turned `yaw_rad` about the vertical, as CaaP's simulator holds one:
    the quaternion `(cos(yaw/2), 0, 0, sin(yaw/2))` (backend_sim.py 272) turned into a matrix as
    MuJoCo's `mju_quat2Mat` does it, so a heading read back off it is the one CaaP read."""
    w, z = math.cos(yaw_rad / 2.0), math.sin(yaw_rad / 2.0)
    q00, q03, q33 = w * w, w * z, z * z
    return np.array(
        [[q00 - q33, -2.0 * q03, 0.0], [2.0 * q03, q00 - q33, 0.0], [0.0, 0.0, q00 + q33]]
    )


def hold_angle(size_m: float, grip_lo_rad: float) -> float:
    """The gripper joint's angle, in radians, at which the jaws stand `size_m` and
    `JAW_CLEARANCE_M` apart: CaaP's bisection (backend_sim.py 233-256) on the chain's jaw gap."""
    lo, hi = grip_lo_rad, JAW_SEARCH_TOP_RAD
    target = size_m + JAW_CLEARANCE_M
    for _ in range(JAW_SEARCH_STEPS):
        mid = 0.5 * (lo + hi)
        if chain.jaw_gap(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def comes_down(bottom_m: float, rising_ms: float, level_m: float) -> float:
    """How long a body, its bottom at `bottom_m` and rising at `rising_ms` (falling below 0),
    takes under `GRAVITY_MS2` for its bottom to come down past `level_m`: 0 for one below that
    height that never rises past it."""
    clear = rising_ms * rising_ms + 2.0 * GRAVITY_MS2 * (bottom_m - level_m)
    if clear < 0.0:
        return 0.0
    return max(0.0, (rising_ms + math.sqrt(clear)) / GRAVITY_MS2)


class Body:
    """An item as it is now: where its centre is (`pos`), how it is turned (`rot`), how fast the
    jaws moved it over their last step (`vel`), where the jaws stop on it, how it sits in them
    while they hold it, and what it rests on."""

    def __init__(self, item: Item, hold_rad: float, hold_pct: float) -> None:
        self.item = item
        self.pos = np.array([float(item.xy[0]), float(item.xy[1]), item.size_m / 2.0])
        self.rot = yaw_rotation(math.radians(item.yaw_deg))
        self.vel = np.zeros(3)
        """Metres a second, what it is thrown at when the jaws let go: 0 while it rests."""
        self.hold_rad = hold_rad
        self.hold_pct = hold_pct
        self.rel_pos = np.zeros(3)
        self.rel_rot = SQUARE
        self.rests_on = "table"
        """What it rests on: the table, the bowl, a bowl's wall, or the jaws while they hold it."""

    @property
    def yaw_deg(self) -> float:
        """Its heading, read off its rotation as CaaP's `cube_yaw_deg` reads it (lines 369-371)."""
        return math.degrees(math.atan2(self.rot[1, 0], self.rot[0, 0]))


class World:
    """A scene's items and bowl, the arm's follower, and the camera, stepped by the follower's
    servo. Every call takes `lock`: the clock steps it on the event loop, and a runner reads it
    from its own thread.

    The senses a program's skills read: `detect_cube`, `refine_cube`, `is_holding` and
    `cube_in_bowl`, each about the scene's first item, the program runner's `Senses`
    (roboglot_caap.so101.senses). Each is handed the reading the runner took the call's answer
    from, and reads the follower instead, as CaaP's simulator read its own joints: on the world's
    clock nothing moves between the loop's read and the runner's answer, so the two are the same.
    `truth` is what a judge and a record read, and `notes` what the world said happened that no
    rule of CaaP's decided."""

    def __init__(
        self,
        scene: Scene,
        follower: SimulatedFollower,
        joint_map: JointMap | None = None,
        tcp_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        self.scene = scene
        self.follower = follower
        self.kin = Kinematics(joint_map, tcp_offset_m)
        self.lock = threading.RLock()
        self.step_s = follower.servo.step_s
        self.steps = 0
        self.attaches = 0
        self.notes: list[str] = []
        self._tcp_local = self.kin.tcp_local_m
        self._grip_lo, grip_hi = self.kin.grip_range_rad
        self._grip_span = grip_hi - self._grip_lo
        self.bodies = [
            Body(item, held := hold_angle(item.size_m, self._grip_lo), self._grip_pct(held))
            for item in scene.items
        ]
        self.held: Body | None = None
        sight = scene.sight
        self._rng = np.random.default_rng(sight.noise_seed) if sight is not None else None
        self._look = np.asarray(sight.look, dtype=np.float64) if sight is not None else None
        self._nominal = self.kin.camera_pose(self._look) if self._look is not None else None
        self._at_look = False
        self.jitter: np.ndarray = np.zeros(5)
        """The look jitter drawn at the latest arrival at the look pose, degrees per arm joint."""
        self._last: Detection | None = None

    # ── time ────────────────────────────────────────────────────────────────────────────

    @property
    def t_s(self) -> float:
        """The world's time: its steps so far, each `step_s`."""
        return self.steps * self.step_s

    def run_to(self, t_s: float) -> int:
        """Step until the world's time reaches `t_s`, a hair either way, and say how many steps
        that took. The clock calls it on every sleep."""
        due = math.floor(t_s / self.step_s + HAIR)
        with self.lock:
            ran = 0
            while self.steps < due:
                self.step()
                ran += 1
            return ran

    def step(self) -> None:
        """One step: the servo, then a held item with the jaws, then the grasp rule, then the
        camera's watch for the look pose (backend_sim.py 298-327)."""
        with self.lock:
            goals = self.follower.step()
            self.steps += 1
            if self.held is not None:
                self._carry(self.held)
            self._grasp(goals)
            self._watch_look()

    # ── the jaws ────────────────────────────────────────────────────────────────────────

    def _grip_rad(self, pct: float) -> float:
        """The gripper's 0 to 100 as the joint's angle (`JointMap.to_sim`)."""
        return self._grip_lo + (pct / 100.0) * self._grip_span

    def _grip_pct(self, rad: float) -> float:
        """The gripper joint's angle as its 0 to 100 (`JointMap.to_real`)."""
        return (rad - self._grip_lo) / self._grip_span * 100.0

    def _gripper(self) -> tuple[np.ndarray, np.ndarray]:
        """The gripper body's position and rotation in the base frame, at the joints' reading."""
        q = self.kin.map.to_sim(self.follower.reading())
        return chain.forward(q[:5])

    def _offset(self, body: Body) -> tuple[np.ndarray, np.ndarray]:
        """Where `body`'s centre is in the gripper's frame, from the jaws' pocket, and the
        gripper's rotation."""
        pos, rot = self._gripper()
        tcp = pos + rot @ self._tcp_local
        return rot.T @ (body.pos - tcp), rot

    def _in_pocket(self, body: Body) -> bool:
        """CaaP's `_pocket_check` (backend_sim.py 378-386)."""
        rule = self.scene.grasp
        offset, rot = self._offset(body)
        if math.hypot(offset[0], offset[1]) > rule.across_m or abs(offset[2]) > rule.along_m:
            return False
        closing = rot[:, 0]
        jaw_yaw = math.degrees(math.atan2(-closing[0], closing[1]))
        return abs(wrap90(jaw_yaw - body.yaw_deg)) <= rule.yaw_deg

    def _grasp(self, goals: Mapping[str, float]) -> None:
        """CaaP's `_update_grasp` (backend_sim.py 388-395), for whichever item the jaws reach
        first in the scene's order."""
        rule = self.scene.grasp
        grip = self._grip_rad(self.follower.positions[GRIPPER])
        asked = self._grip_rad(goals[GRIPPER])
        if self.held is None:
            if asked < grip - rule.closing_rad:
                for body in self.bodies:
                    if grip <= body.hold_rad + rule.near_rad and self._in_pocket(body):
                        self._attach(body)
                        return
        elif (
            grip > self.held.hold_rad + rule.near_rad and asked > self.held.hold_rad + rule.near_rad
        ):
            self._let_go()

    def _attach(self, body: Body) -> None:
        """CaaP's `_attach` (backend_sim.py 397-407): centred and squared in the jaws, its offset
        along the approach axis kept, and the jaws stopped on it."""
        offset, _ = self._offset(body)
        body.rel_pos = self._tcp_local + np.array([0.0, 0.0, float(offset[2])])
        body.rel_rot = SQUARE
        body.rests_on = "jaws"
        self.held = body
        self.attaches += 1
        self.follower.jaw_stop = body.hold_pct
        self.follower.held = True
        self._carry(body)
        body.vel = np.zeros(3)  # the jaws centring it is no throw

    def _carry(self, body: Body) -> None:
        """CaaP's `_carry_cube` (backend_sim.py 409-419): the item goes where the gripper goes,
        and its speed is how far that took it this step."""
        pos, rot = self._gripper()
        moved = pos + rot @ body.rel_pos
        body.vel = (moved - body.pos) / self.step_s
        body.pos = moved
        body.rot = rot @ body.rel_rot

    def _let_go(self) -> None:
        """The jaws open off the held item, which falls (`_fall`)."""
        body = self.held
        if body is None:
            return
        self.held = None
        self.follower.jaw_stop = None
        self.follower.held = False
        self._fall(body)

    def _fall(self, body: Body) -> None:
        """Straight down, at once, flat and keeping its heading, onto whatever is under its
        footprint: the bowl's floor, the table, or a bowl's wall, where it stays (the module's
        docstring says why). Where CaaP's simulator would have thrown it elsewhere, a note says
        so (`_thrown`)."""
        yaw = math.atan2(body.rot[1, 0], body.rot[0, 0])
        body.rot = yaw_rotation(yaw)
        half = body.item.size_m / 2.0
        reach = half * (abs(math.cos(yaw)) + abs(math.sin(yaw)))
        x, y = float(body.pos[0]), float(body.pos[1])
        rests_on, z = "table", half
        bowl = self.scene.bowl
        if bowl is not None:
            rests_on = bowl.under((x, y), reach)
            z = {"bowl": bowl.floor_m, "wall": bowl.wall_h_m, "table": 0.0}[rests_on] + half
            if rests_on == "wall":
                self.notes.append(
                    f"at {self.t_s:.2f} s the jaws let go of {body.item.name} over the bowl's "
                    f"wall, at ({x:.3f}, {y:.3f}): MuJoCo would have tipped it in or out, and the "
                    "dry run leaves it on the wall, outside the bowl"
                )
            thrown = bowl.under(self._thrown(body, bowl.wall_h_m), reach)
            if thrown != rests_on:
                lands = {
                    "bowl": "into the bowl",
                    "wall": "onto the bowl's wall",
                    "table": "onto the table",
                }
                speed = float(np.linalg.norm(body.vel))
                self.notes.append(
                    f"at {self.t_s:.2f} s the jaws let go of {body.item.name} moving at "
                    f"{speed:.2f} m/s: CaaP's simulator would have thrown it {lands[thrown]}, and "
                    f"the dry run drops it straight down {lands[rests_on]}"
                )
        body.pos = np.array([x, y, z])
        body.vel = np.zeros(3)
        body.rests_on = rests_on

    def _thrown(self, body: Body, level_m: float) -> tuple[float, float]:
        """Where `body` would be over, thrown as CaaP's simulator threw it at the speed the carry
        gave it (`THROW_MS`), when its bottom comes down past `level_m` under MuJoCo's gravity:
        till then it touches nothing, as nothing on the table stands higher than the bowl's walls,
        the arm touches nothing, and items never touch each other."""
        vx, vy, vz = (float(v) for v in np.clip(body.vel, -THROW_MS, THROW_MS))
        flight = comes_down(float(body.pos[2]) - body.item.size_m / 2.0, vz, level_m)
        return float(body.pos[0]) + vx * flight, float(body.pos[1]) + vy * flight

    # ── the camera ──────────────────────────────────────────────────────────────────────

    def _watch_look(self) -> None:
        """A fresh arrival within `Sight.tol_deg` of the look pose draws the pose's jitter, five
        values within `Sight.jitter_deg` (backend_sim.py 319-327)."""
        sight = self.scene.sight
        if sight is None or self._rng is None or self._look is None:
            return
        reading = self.follower.reading()
        at_look = float(np.max(np.abs(reading[:5] - self._look[:5]))) <= sight.tol_deg
        if at_look and not self._at_look:
            self.jitter = np.array(uniform(self._rng, -sight.jitter_deg, sight.jitter_deg, 5))
        self._at_look = at_look

    def _focal_px(self, sight: Sight) -> float:
        return (sight.image[1] / 2.0) / math.tan(math.radians(chain.CAMERA_FOVY_DEG) / 2.0)

    def _project(
        self, sight: Sight, cam_pos: np.ndarray, cam_rot: np.ndarray, point: np.ndarray
    ) -> tuple[float, float] | None:
        """Where `point` falls in the picture, None behind the camera (backend_sim.py 441-446)."""
        local = cam_rot.T @ (point - cam_pos)
        if local[2] >= -1e-6:
            return None
        f = self._focal_px(sight)
        width, height = sight.image
        return width / 2.0 + f * local[0] / -local[2], height / 2.0 - f * local[1] / -local[2]

    def _seen(self) -> Detection:
        """The first item's true place and heading, as a spot the cell names gives it on the arm:
        a scene with no `Sight` answers a detection with this."""
        body = self.bodies[0]
        return Detection(
            x=float(body.pos[0]), y=float(body.pos[1]), yaw_deg=wrap90(body.yaw_deg), conf=1.0
        )

    def detect_cube(self, reading: Reading | None = None) -> Detection | None:
        """The first item where the camera finds it, or None: CaaP's `detect_cube`
        (backend_sim.py 448-487), drawing on the scene's generator as it did. Without a `Sight`,
        the item's true place, wherever the arm is, unless the jaws hold it."""
        with self.lock:
            sight, body = self.scene.sight, self.bodies[0]
            if sight is None or self._rng is None or self._look is None:
                return None if body is self.held else self._seen()
            joints = self.follower.reading()
            if float(np.max(np.abs(joints[:5] - self._look[:5]))) > sight.tol_deg:
                return None
            pos = body.pos
            if body is self.held or pos[2] > body.item.size_m:
                return None
            x0, x1, y0, y1 = sight.seen
            margin = sight.margin_m
            if not (x0 - margin <= pos[0] <= x1 + margin and y0 - margin <= pos[1] <= y1 + margin):
                return None
            jitter = self.jitter
            cam_pos, cam_rot = self.kin.camera_pose(np.append(joints[:5] + jitter, joints[5]))
            uv = self._project(sight, cam_pos, cam_rot, pos)
            if uv is None:
                return None
            u = uv[0] + float(self._rng.normal(0.0, sight.pixel_px))
            v = uv[1] + float(self._rng.normal(0.0, sight.pixel_px))
            width, height = sight.image
            edge = sight.edge_px
            if not (edge <= u <= width - edge and edge <= v <= height - edge):
                return None
            assert self._nominal is not None
            nom_pos, nom_rot = self._nominal
            f = self._focal_px(sight)
            ray = nom_rot @ np.array([(u - width / 2.0) / f, -(v - height / 2.0) / f, -1.0])
            t = (body.item.size_m / 2.0 - nom_pos[2]) / ray[2]
            hit = nom_pos + t * ray
            noise = float(self._rng.normal(0.0, sight.yaw_noise_deg))
            yaw = wrap90(body.yaw_deg + float(jitter[4]) + noise)
            found = Detection(
                x=float(hit[0] + sight.bias_m[0]),
                y=float(hit[1] + sight.bias_m[1]),
                yaw_deg=float(yaw),
                conf=sight.conf,
                u=float(u),
                v=float(v),
            )
            self._last = found
            return found

    def refine_cube(
        self, hover_z: float = 0.05, reading: Reading | None = None
    ) -> Detection | None:
        """The last detection again while the first item still rests in reach, or None: CaaP's
        `refine_cube` (backend_sim.py 489-498), which cannot see better from a hover because the
        camera rides on the arm. Without a `Sight`, the item's true place."""
        with self.lock:
            body = self.bodies[0]
            if body is self.held or body.pos[2] > body.item.size_m:
                return None
            if self.scene.sight is None:
                return self._seen()
            return self._last

    # ── what is so ──────────────────────────────────────────────────────────────────────

    def is_holding(self, reading: Reading | None = None) -> bool:
        """The jaws have an item and the gripper reads more than `Grasp.held_rad` above the low
        end of its range: CaaP's `is_holding` (backend_sim.py 427-428)."""
        with self.lock:
            grip = self._grip_rad(self.follower.positions[GRIPPER])
            return self.held is not None and grip > self._grip_lo + self.scene.grasp.held_rad

    def in_bowl(self, body: Body) -> bool:
        """`body`'s centre inside the bowl's inner walls and lower than their top: CaaP's
        `cube_in_bowl` (backend_sim.py 430-438). Never, in a scene with no bowl."""
        bowl = self.scene.bowl
        if bowl is None:
            return False
        x, y, z = (float(v) for v in body.pos)
        return (
            abs(x - bowl.xy[0]) <= bowl.inner_m[0] / 2.0
            and abs(y - bowl.xy[1]) <= bowl.inner_m[1] / 2.0
            and z < bowl.wall_h_m
        )

    def cube_in_bowl(self, reading: Reading | None = None) -> bool:
        """The first item in the bowl (`in_bowl`)."""
        with self.lock:
            return self.in_bowl(self.bodies[0])

    def truth(self) -> dict[str, Any]:
        """Where everything is: each item's centre, heading, what it rests on and whether it is
        in the bowl, the joints' reading, the jaws' pocket, the world's time, and the scene's
        first item as CaaP's `truth` gave its cube (backend_sim.py 531-546)."""
        with self.lock:
            reading = self.follower.reading()
            pos, rot = self._gripper()
            first = self.bodies[0]
            return {
                "items": [
                    {
                        "name": body.item.name,
                        "xyz": [float(v) for v in body.pos],
                        "yaw_deg": body.yaw_deg,
                        "rests_on": body.rests_on,
                        "in_bowl": self.in_bowl(body),
                    }
                    for body in self.bodies
                ],
                "joints": {joint: float(reading[i]) for i, joint in enumerate(JOINTS)},
                "cube_xyz": [float(v) for v in first.pos],
                "cube_yaw_deg": first.yaw_deg,
                "attached": self.held is not None,
                "in_bowl": self.in_bowl(first),
                "gripper": float(reading[5]),
                "tcp": [float(v) for v in pos + rot @ self._tcp_local],
                "time_s": self.t_s,
                "hold_pct": first.hold_pct,
            }


__all__ = [
    "BOWL_FLOOR_M",
    "BOWL_WALL_M",
    "Body",
    "Bowl",
    "Grasp",
    "Item",
    "Judge",
    "Scene",
    "Sight",
    "World",
    "hold_angle",
    "wrap90",
    "yaw_rotation",
]
