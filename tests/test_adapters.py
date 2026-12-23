"""Adapters wrap robots; the Microduck one must be a no-op over the 0.3 transports."""

from __future__ import annotations

import inspect

import pytest

import roboglot.safety
from roboglot.adapters.base import RobotAdapter, adapter_name, backend_name
from roboglot.glotfile.parser import parse_glot_text
from roboglot.perception import ASSUMED_LENS
from roboglot.perception.base import Detection
from roboglot.safety import Executor
from roboglot.transport.base import Intent, Posture, RobotState
from roboglot.transport.mock import MockTransport
from roboglot.verbs.registry import default_registry, registry_from_manifest
from roboglot_microduck import MicroduckAdapter
from tests.adapter_layout import UNPUBLISHED

GLOT = parse_glot_text(
    "---\nglot: 0\nname: t\ndescription: d\nverbs:\n  allow: [walk, kick, quack, get_frame]\n"
    "success: [x]\n---\n# T\nx\n"
)
SCRIPT: list[tuple[str, dict[str, float | str]]] = [
    ("walk", {"vx": 0.1, "duration_s": 0.3}),
    ("kick", {"leg": "left"}),
    ("quack", {"text": "hello there"}),
    ("get_frame", {}),
]


async def test_a_microduck_with_no_camera_does_not_advertise_the_verbs_that_need_one() -> None:
    """Upstream serves no frames over robotd's socket, so `--camera-url` is the whole camera.

    The manifest used to say `camera` either way, which made `observe` a core verb on a run
    that could only ever answer "this transport has no camera".
    """
    from roboglot_microduck import microduck_manifest

    seeing = microduck_manifest("jsonrpc", camera=True)
    blind = microduck_manifest("jsonrpc", camera=False)
    needs_eyes = {"observe", "go_to", "search_scan", "approach_and"}
    assert needs_eyes <= set(seeing.verb_names())
    assert not (needs_eyes & set(blind.verb_names()))
    assert "camera" in seeing.sensors and "camera" not in blind.sensors
    # the verbs that do not look are unaffected
    assert {"move", "stop", "say", "gaze", "quack"} <= set(blind.verb_names())


async def test_the_lens_a_microducks_camera_reports_goes_in_its_manifest() -> None:
    """`roboglot run` takes the lens its detector measures bearings through from the manifest's
    `camera_fov_deg` when no `--fov-deg` names one, and `serve-mcp` has no `--fov-deg` at all.
    A real Microduck camera that reports its lens puts it there at connect, and a body that
    reports none, or something that is not a lens, leaves the limits as they were."""
    from roboglot_microduck import microduck_manifest

    assert microduck_manifest("jsonrpc", camera_fov_deg=41.5).limits["camera_fov_deg"] == 41.5
    assert "camera_fov_deg" not in microduck_manifest("jsonrpc").limits
    blind = microduck_manifest("jsonrpc", camera=False, camera_fov_deg=41.5)
    assert "camera_fov_deg" not in blind.limits, "a lens without a camera is no lens"
    # a lens nobody measured carries the words of its assumption, which the detector reads
    said = "the module's design"
    assumed = microduck_manifest("jsonrpc", camera_fov_deg=41.5, camera_fov_assumed=said)
    assert assumed.extras[ASSUMED_LENS] == said
    assert ASSUMED_LENS not in microduck_manifest("jsonrpc", camera_fov_deg=41.5).extras
    assert ASSUMED_LENS not in microduck_manifest("jsonrpc", camera_fov_assumed=said).extras

    reporting = MockTransport()
    reporting.camera_fov_deg = 41.5  # type: ignore[attr-defined]
    manifest = await MicroduckAdapter(reporting).connect()
    assert manifest.limits["camera_fov_deg"] == 41.5
    plain = await MicroduckAdapter(MockTransport()).connect()
    assert set(plain.limits) == {"max_vx", "max_vy", "max_wz"}, "the mock reports no lens"
    for odd in (0, -37.4, 180, 360.0, float("nan"), float("inf"), "37.4", True):
        garbled = MockTransport()
        garbled.camera_fov_deg = odd  # type: ignore[attr-defined]
        assert "camera_fov_deg" not in (await MicroduckAdapter(garbled).connect()).limits, odd


def test_each_package_makes_its_body_through_the_one_path() -> None:
    """`make_for` is what the Microduck's `make` and any other body of its family's come to, so a
    fix to how a transport is built reaches both. Each gets an adapter of its own class over its
    own body. No other body of the family ships, so the second is the suite's stand-in
    (`tests/fake_robotd.py`)."""
    from roboglot_microduck import MICRODUCK, make_for
    from roboglot_microduck import make as make_microduck
    from tests.fake_robotd import STAND_IN, StandInAdapter

    assert type(make_microduck("mock")) is MicroduckAdapter
    duck = make_for(MICRODUCK, "mock", MicroduckAdapter, robot_id="d")
    shim = make_for(STAND_IN, "mock", StandInAdapter, robot_id="h")
    assert type(duck) is MicroduckAdapter and duck.body is MICRODUCK
    assert type(shim) is StandInAdapter and shim.body is STAND_IN
    assert (duck.robot_id, shim.robot_id) == ("d", "h")


def test_a_body_of_the_family_is_a_robot_adapter_though_it_is_one_record_over_the_microducks() -> (
    None
):
    """Its adapter subclasses the Microduck's and fixes the body, and `RobotAdapter` is a protocol
    read at run time, so nothing else would notice a member lost in the subclass."""
    from roboglot_microduck import make_for
    from tests.fake_robotd import STAND_IN, StandInAdapter

    assert isinstance(make_for(STAND_IN, "mock", StandInAdapter), RobotAdapter)


async def test_connect_returns_the_manifest_and_the_registry_matches_the_default() -> None:
    adapter = MicroduckAdapter(MockTransport())
    assert isinstance(adapter, RobotAdapter)
    assert adapter.manifest is None
    manifest = await adapter.connect()
    assert manifest.model == "microduck" and manifest.backend == "mock"
    assert manifest.safety_authority.native == "robotd_deadman"
    assert adapter.transport.connected
    registry = registry_from_manifest(manifest, adapter)
    assert registry.names() == default_registry().names()
    assert backend_name(adapter) == "mock" and adapter_name(adapter) == "microduck"
    assert backend_name(MockTransport()) == "mock" and adapter_name(MockTransport()) is None
    await adapter.disconnect()
    assert not adapter.transport.connected


async def _run_script(executor: Executor) -> list[dict[str, object]]:
    for name, params in SCRIPT:
        result = await executor.run_verb(name, dict(params))
        assert result.ok, result.summary
    mock = getattr(executor.transport, "transport", executor.transport)  # unwrap the adapter
    return [i.model_dump() for i in mock.intents]


async def test_adapter_emits_exactly_the_intents_of_the_bare_transport() -> None:
    bare = MockTransport()
    await bare.connect()
    plain = await _run_script(Executor(default_registry(), bare, contract=GLOT.frontmatter))

    adapter = MicroduckAdapter(MockTransport())
    manifest = await adapter.connect()
    wrapped = await _run_script(
        Executor(registry_from_manifest(manifest, adapter), adapter, contract=GLOT.frontmatter)
    )
    assert wrapped == plain
    assert plain[0] == Intent.move(0.1, 0.0, 0.0).model_dump()


async def test_preconditions_come_from_the_adapter_by_name() -> None:
    fallen = MicroduckAdapter(MockTransport(states=[RobotState(fallen=True, posture="fallen")]))
    manifest = await fallen.connect()
    ex = Executor(registry_from_manifest(manifest, fallen), fallen, contract=GLOT.frontmatter)
    result = await ex.run_verb("walk")
    assert not result.ok and "fallen" in result.summary
    assert fallen.transport.intents_of("move") == []  # type: ignore[attr-defined]

    # a different robot can attach a different meaning to the same condition name
    custom = registry_from_manifest(
        manifest,
        implementations=fallen.implementations(),
        conditions={"standing": lambda _s: "nope, custom", "not_fallen": lambda _s: None},
    )
    ex = Executor(custom, MicroduckAdapter(MockTransport()), contract=GLOT.frontmatter)
    result = await ex.run_verb("move")
    assert not result.ok and "nope, custom" in result.summary


class _BallAhead:
    """Sees the ball a metre ahead on every frame, so a verb let through would walk at it."""

    name = "ball_ahead"

    def detect(self, image: object) -> list[Detection]:
        return [Detection(label="ball", cx=0.5, cy=0.5, area=0.01, est_distance_m=1.0)]


WALKS_ON_SIGHT = ("go_to", "search_scan", "approach_and")
SIGHTED = parse_glot_text(
    "---\nglot: 0\nname: t\ndescription: d\nverbs:\n"
    "  allow: [walk, kick, grab, go_to, search_scan, approach_and]\nsuccess: [x]\n---\n# T\nx\n"
)


@pytest.mark.parametrize("posture", ["sitting", "fallen"])
async def test_the_verbs_that_walk_on_what_the_camera_sees_need_the_duck_standing(
    posture: Posture,
) -> None:
    """`go_to`, `search_scan` and `approach_and` walk the duck as surely as `move`, and had no
    precondition at all, so a seated or fallen duck was steered at a ball for as long as the
    verb ran. They need `standing` now, which a blind manifest leaves out with the verbs."""
    from roboglot_microduck import microduck_manifest

    seeing = microduck_manifest("jsonrpc")
    for verb in WALKS_ON_SIGHT:
        assert seeing.preconditions[verb] == seeing.preconditions["move"] == ["standing"]
    assert not set(WALKS_ON_SIGHT) & set(microduck_manifest("jsonrpc", camera=False).preconditions)

    down = MicroduckAdapter(
        MockTransport(states=[RobotState(posture=posture, fallen=posture == "fallen")])
    )
    manifest = await down.connect()
    ex = Executor(
        registry_from_manifest(manifest, down),
        down,
        contract=SIGHTED.frontmatter,
        detector=_BallAhead(),
    )
    for verb, params in (
        ("go_to", {}),
        ("search_scan", {}),
        ("approach_and", {"then": "kick"}),
    ):
        result = await ex.run_verb(verb, params)
        assert not result.ok and posture in result.summary, (verb, result.summary)
    assert down.transport.intents_of("move") == []  # type: ignore[attr-defined]


async def test_a_posture_nobody_can_vouch_for_refuses_every_verb_that_walks() -> None:
    """`unknown` used to pass `standing`. The mock never reports it, but a real robot does for
    everything Roboglot cannot vouch for, and says why in `posture_reason`.
    The mock here would take every twist it was sent, so only the precondition stands between
    an unknown duck and a walk."""
    why = "robotd reports policy 'homing' (the joints are ramping to the home pose)"
    unknown = MicroduckAdapter(
        MockTransport(states=[RobotState(posture="unknown", extras={"posture_reason": why})])
    )
    manifest = await unknown.connect()
    ex = Executor(
        registry_from_manifest(manifest, unknown),
        unknown,
        contract=SIGHTED.frontmatter,
        detector=_BallAhead(),
    )
    for verb in ("walk", "kick", "grab", *WALKS_ON_SIGHT):
        result = await ex.run_verb(verb, {"then": "kick"} if verb == "approach_and" else {})
        assert not result.ok and f"posture is unknown ({why})" in result.summary, verb
    assert unknown.transport.intents == []  # type: ignore[attr-defined]


def test_the_executor_hardcodes_no_posture() -> None:
    source = inspect.getsource(roboglot.safety)
    assert "sitting" not in source and "fallen" not in source


def test_robot_spec_parsing() -> None:
    from roboglot.adapters.base import AdapterError
    from roboglot.adapters.factory import RobotSpec, parse_robot_spec, parse_robots

    assert parse_robot_spec("microduck:mock") == RobotSpec("microduck", "mock")
    assert parse_robot_spec("microduck") == RobotSpec("microduck", "mock")  # first backend
    assert parse_robot_spec(" Microduck:JSONRPC ").key == "microduck:jsonrpc"
    with pytest.raises(AdapterError, match="unknown adapter 'bogus'; choose one of"):
        parse_robot_spec("bogus:mock")
    with pytest.raises(
        AdapterError, match=r"unknown backend 'usb' for microduck; choose one of mock, jsonrpc$"
    ):
        parse_robot_spec("microduck:usb")
    specs = parse_robots("duck=microduck:jsonrpc, other=microduck:mock")
    assert [s.robot_id for s in specs] == ["duck", "other"]
    assert specs[1].key == "microduck:mock"
    with pytest.raises(AdapterError, match="name=<adapter>"):
        parse_robots("microduck:jsonrpc")
    with pytest.raises(AdapterError, match="duplicate robot name"):
        parse_robots("a=microduck:jsonrpc,a=microduck:mock")


def test_resolve_robot_is_the_flag_then_the_task_file_then_whatever_is_installed() -> None:
    """0.4's `--transport X` alias was promised for removal in 0.5, and is gone. With nothing
    named, and every adapter installed as it is here, there is no body to fall back to."""
    import inspect

    from roboglot.adapters import factory
    from roboglot.adapters.factory import resolve_robot

    assert resolve_robot("microduck:mock").key == "microduck:mock"
    assert resolve_robot(None, glot_default="microduck:mock").key == "microduck:mock"
    with pytest.raises(factory.NoRobotNamed, match="no robot named: --robot <adapter>:<backend>"):
        resolve_robot(None)
    assert "transport" not in inspect.signature(resolve_robot).parameters
    assert not hasattr(factory, "warn_once") and not hasattr(factory, "reset_warnings")


@pytest.mark.parametrize("order", ["the official first", "the fork first"])
def test_a_name_roboglot_publishes_is_taken_only_from_its_own_package(
    monkeypatch: pytest.MonkeyPatch, order: str
) -> None:
    """Any distribution may declare a `roboglot.adapters` entry point under any name, and the
    last one iterated kept it, silently: a fork of the arm's package beside the official one
    replaced its module, and a module with no `REST_POSE_BACKENDS` dropped the refusal of a real
    arm with no rest pose (ADR-0058). Now a name Roboglot publishes comes only from its own
    package, in either order; the fork is left out and named, with its distribution, in the
    adapters' rows and table and in the refusal of a missing adapter, as the boards do; a third
    party's name is taken from whoever declares it; and the machine's own entry points, one
    claimant per name, list exactly as they did. The machine's real entry points, and stand-ins
    for the fork's and the third party's (`colorsys` declares nothing of an adapter's)."""
    import importlib.metadata
    from types import SimpleNamespace

    from rich.console import Console

    from roboglot import ui
    from roboglot.adapters import factory
    from roboglot.adapters.base import AdapterNotInstalled
    from roboglot.adapters.catalogue import ENTRY_POINT_GROUP

    entry_points = importlib.metadata.entry_points
    own = list(entry_points(group=ENTRY_POINT_GROUP))
    official = next(ep for ep in own if ep.name == "lerobot")

    def claim(name: str, distribution: str) -> object:
        dist = SimpleNamespace(name=distribution, version="9.9")
        return SimpleNamespace(name=name, value="colorsys", group=ENTRY_POINT_GROUP, dist=dist)

    fork, acme = claim("lerobot", "roboglot-lerobot-fork"), claim("acme", "acme-robots")
    claims = [official, fork] if order == "the official first" else [fork, official]

    def installed(points: list[object]) -> None:
        def listed(**kw: object) -> object:
            return points if kw.get("group") == ENTRY_POINT_GROUP else entry_points(**kw)

        monkeypatch.setattr(importlib.metadata, "entry_points", listed)
        factory._installed.cache_clear()

    said = "roboglot-lerobot-fork 9.9 also declares the lerobot adapter, which Roboglot takes "
    said += "only from its own package, roboglot-lerobot, so it was left out"
    try:
        installed([*(ep for ep in own if ep.name != "lerobot"), *claims, acme])
        assert factory._installed()["lerobot"] == "roboglot_lerobot"
        assert factory.needs_rest_pose("lerobot:real"), "the arm's rest-pose refusal stands"
        assert factory._installed()["acme"] == "colorsys", "a third party's name is theirs"
        assert factory.left_out() == {"lerobot": ["roboglot-lerobot-fork 9.9"]}
        rows = {row["name"]: row for row in factory.list_adapters()}
        assert rows["lerobot"]["left_out"] == said
        assert [name for name, row in rows.items() if "left_out" in row] == ["lerobot"]
        console = Console(width=1000, record=True, color_system=None)
        console.print(ui.adapters_table(list(rows.values())))
        table = console.export_text()  # folded inside its cell: each end of the sentence
        assert "roboglot-lerobot-fork 9.9 also declares" in table, table
        assert "so it was left out" in table, table
        # the fork alone: the official package is missing, and the refusal names the fork
        installed([*(ep for ep in own if ep.name != "lerobot"), fork])
        with pytest.raises(AdapterNotInstalled) as missing:
            factory.describe(factory.parse_robot_spec("lerobot:mock"))
        assert str(missing.value) == (
            f"adapter 'lerobot' needs an extra: uv pip install 'roboglot[lerobot]'; {said}"
        )
        # one claimant per name, as on every machine that installed Roboglot's own
        installed(own)
        assert factory.left_out() == {}
        assert not [row for row in factory.list_adapters() if "left_out" in row]
    finally:
        monkeypatch.undo()
        factory._installed.cache_clear()


def test_a_removed_adapters_own_old_package_left_installed_is_not_driven(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An upgrade can leave `roboglot-moss` 0.35.0 installed after 0.36.0 took the adapter out,
    and it still declares `moss`. Taken as any other name Roboglot does not publish, it was a
    third party's adapter: listed, parsed and built on a core that no longer carries what it was
    written against, past the check that refuses one of Roboglot's own from another release. Now
    the refusal that names the release stands, and the same name from someone else's package is
    theirs, as any third party's is. Stand-ins for both claims (`colorsys` declares nothing of an
    adapter's)."""
    import importlib.metadata
    from types import SimpleNamespace

    from roboglot.adapters import factory
    from roboglot.adapters.base import AdapterError
    from roboglot.adapters.catalogue import ENTRY_POINT_GROUP

    entry_points = importlib.metadata.entry_points
    own = list(entry_points(group=ENTRY_POINT_GROUP))

    def claim(name: str, distribution: str) -> object:
        dist = SimpleNamespace(name=distribution, version="0.35.0")
        return SimpleNamespace(name=name, value="colorsys", group=ENTRY_POINT_GROUP, dist=dist)

    def installed(points: list[object]) -> None:
        def listed(**kw: object) -> object:
            return points if kw.get("group") == ENTRY_POINT_GROUP else entry_points(**kw)

        monkeypatch.setattr(importlib.metadata, "entry_points", listed)
        factory._installed.cache_clear()

    try:
        installed([*own, claim("moss", "roboglot-moss"), claim("huebot", "roboglot_huebot")])
        assert not {"moss", "huebot"} & set(factory.adapter_names())
        for name in ("moss", "huebot"):
            with pytest.raises(AdapterError, match=f"'{name}': Roboglot 0.36.0 removed it"):
                factory.parse_robot_spec(f"{name}:mock")
        installed([*own, claim("moss", "acme-moss")])
        assert factory._installed()["moss"] == "colorsys", "a third party's name is theirs"
    finally:
        monkeypatch.undo()
        factory._installed.cache_clear()


async def test_factory_describes_and_makes_adapters() -> None:
    from roboglot.adapters.factory import (
        describe,
        list_adapters,
        make_adapter,
        parse_robot_spec,
        registry_for,
    )

    spec = parse_robot_spec("microduck:mock")
    static = describe(spec)
    assert static.model == "microduck" and static.backend == "mock" and static.id == "microduck"
    # the default is the mock's vocabulary without its places, and the mock says where the duck
    # is: the place verbs and nothing else
    assert set(registry_for(spec).names()) == set(default_registry().names()) | {
        "map",
        "mark_place",
        "forget_place",
        "go_to_place",
    }
    adapter = make_adapter("microduck:mock")
    live = await adapter.connect()
    assert live.digest() == static.digest()  # the static description is the real one
    rows = list_adapters()
    assert [r["name"] for r in rows] == [
        "microduck",
        "lerobot",
        "rosbridge",
        "open_duck",
        "xlerobot",
        "alohamini",
        "toddlerbot",
        "rosarm",
        "described",
        *UNPUBLISHED,  # installed in a checkout, and after every robot Roboglot publishes
    ]
    assert rows[0]["installed"] and rows[0]["backends"] == ["mock", "jsonrpc"]
    assert rows[1]["extra"] == "roboglot[lerobot]" and "real" in rows[1]["backends"]


async def test_health_wraps_the_heartbeat() -> None:
    healthy = MicroduckAdapter(MockTransport())
    await healthy.connect()
    report = await healthy.health()
    assert report.ok and report.battery_percent == 88 and report.extras["posture"] == "standing"

    sick = MicroduckAdapter(MockTransport(fail_heartbeat_after=0))
    await sick.connect()
    report = await sick.health()
    assert not report.ok and report.reason and "heartbeat" in report.reason


# ── the bodies that are not an arm: rest poses and cameras they do not have ─────────────

PARKS_NOTHING = (
    "microduck:mock",
    "rosbridge:mock",
    "open_duck:mock",
    "xlerobot:mock",
    "alohamini:mock",
    "toddlerbot:mock",
)
"""Every adapter but lerobot and rosarm: the bodies that hold their own posture when the power
goes. rosarm parks nothing either, and says why in words of its own, which
tests/test_rosarm_adapter.py holds."""

ADDRESSES: dict[str, str] = {}
"""What a body needs to be built at all, for one that refuses to be built without an address.
None of these does today. Building one connects to nothing."""

ONE_CAMERA = (
    "microduck:mock",
    "open_duck:mock",
    "rosbridge:mock",
    "xlerobot:mock",
    "alohamini:mock",
    "toddlerbot:mock",
    "lerobot:mock",
)
"""Every spec outside `MULTI_CAMERA_SPECS`, which is the LeRobot arm, `lerobot:real`, and
nothing else, but rosarm's two, which read no camera, as tests/test_rosarm_adapter.py says."""


@pytest.mark.parametrize("spec", PARKS_NOTHING)
async def test_a_body_that_cannot_park_refuses_a_rest_pose_instead_of_ignoring_it(
    spec: str,
) -> None:
    """A rest pose is a joint-angle map for an arm that goes limp when it is disconnected,
    and none of these bodies is one. The only way a pose reaches one is a hand-edited
    `robots.json`, and taking it without ever driving to it would read as a promise Roboglot
    is keeping, so the file names itself instead."""
    from roboglot.adapters.base import AdapterError, RestResult
    from roboglot.adapters.factory import make_adapter

    with pytest.raises(AdapterError, match="does not return to a rest pose"):
        make_adapter(spec, rest_pose={"shoulder_pan": 1.0})

    parked = await make_adapter(spec, address=ADDRESSES.get(spec)).go_to_rest()
    assert parked == RestResult.none()
    assert not parked.recorded and not parked.reached


@pytest.mark.parametrize("spec", ONE_CAMERA)
def test_a_one_camera_body_refuses_a_second_camera_url_instead_of_dropping_it(spec: str) -> None:
    """`--camera-url` is repeatable because the LeRobot arm reads several cameras, and a flag
    that repeats on the command line repeats for every body. Opening the first url and
    quietly dropping the rest would put the reason the second camera is missing nowhere on
    the screen, so a body that reads one refuses and names the body that reads several."""
    from roboglot.adapters.base import AdapterError
    from roboglot.adapters.factory import make_adapter

    with pytest.raises(AdapterError) as refusal:
        make_adapter(spec, camera_url=["opencv://0?name=top", "opencv://1?name=side"])
    assert str(refusal.value) == (
        f"{spec} takes one --camera-url and 2 were given; only lerobot:real takes several"
    )
