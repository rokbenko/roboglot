"""What connecting each real backend takes, as the core catalogue says it for the README's table
of real robots, held to the transport modules' own code: the table can never show a default
address or a token variable the transport does not use (`roboglot.adapters.catalogue.Connect`)."""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

from roboglot.adapters import factory
from roboglot.adapters.catalogue import ADAPTERS, BY_NAME, Connect
from roboglot.perception import is_mock

BLOCKS = {info.name: info.connect for info in ADAPTERS}


def test_every_real_backend_of_the_ten_says_how_to_connect_it_and_no_mock_does() -> None:
    for info in ADAPTERS:
        # a backend described on an adapter is bound code its make() refuses until somebody names
        # a date (ADR-0076): there is nothing to connect yet, so it has no block
        refused = {b for b, tier in info.tiers.items() if tier.name == "described"}
        real = sorted(b for b in info.backends if not is_mock(b) and b not in refused)
        assert sorted(info.connect) == real, info.name
        # ADR-0076: a backend with a connect block is one that reaches a robot, which is what
        # the bound and verified tiers mean, so the two lists are one list
        reaching = sorted(b for b, tier in info.tiers.items() if tier.name in ("bound", "verified"))
        assert sorted(info.connect) == reaching, info.name
        for block in info.connect.values():
            assert block.address and block.example and block.on_robot, info.name


def test_the_alohamini_setup_names_the_commit_roboglot_read() -> None:
    """What a stop has to say depends on upstream's commit, and upstream's newest release is a host
    Roboglot cannot read. The block said to install upstream on the robot and named no commit."""
    from roboglot_alohamini import upstream_api as up

    zmq = BY_NAME["alohamini"].connect["zmq"]
    assert up.PIN[:7] in zmq.on_robot and up.PIN in zmq.first, zmq


def test_the_described_row_connects_nothing() -> None:
    """Its backends are bodies Roboglot drives no part of (ADR-0077): nothing to connect, and a
    row saying how to connect one would be a claim the body cannot keep."""
    described = BY_NAME["described"]
    assert described.kind == "described" and not described.connect
    assert not any(is_mock(b) for b in described.backends)


def test_each_block_names_its_own_adapters_page() -> None:
    for info in ADAPTERS:
        if not info.connect:
            continue  # rosarm, which connects nothing until an owner names a date
        docs = importlib.import_module(f"roboglot_{info.name}").UPSTREAMS[0][2]
        assert {block.docs for block in info.connect.values()} == {docs}, info.name


def test_a_default_address_is_the_one_its_transport_uses() -> None:
    from roboglot_alohamini.zmq_host import split_address as alohamini_split
    from roboglot_microduck.transports.jsonrpc_unix import default_address
    from roboglot_open_duck.bridge import OpenDuckBridge
    from roboglot_rosbridge.ws import DEFAULT_ADDRESS
    from roboglot_toddlerbot.bridge import ToddlerBotBridge
    from roboglot_xlerobot.zmq_host import split_address as xlerobot_split

    assert BLOCKS["microduck"]["jsonrpc"].default == default_address()
    assert BLOCKS["rosbridge"]["ws"].default == DEFAULT_ADDRESS
    assert BLOCKS["open_duck"]["bridge"].default == OpenDuckBridge().address
    assert BLOCKS["toddlerbot"]["bridge"].default == ToddlerBotBridge().address
    assert xlerobot_split(BLOCKS["xlerobot"]["zmq"].default) == xlerobot_split(None)
    assert alohamini_split(BLOCKS["alohamini"]["zmq"].default) == alohamini_split(None)


def test_a_backend_with_no_default_is_one_its_transport_refuses_without_an_address() -> None:
    from roboglot_lerobot.real import check_port

    assert BLOCKS["lerobot"]["real"].default is None
    with pytest.raises(Exception, match="--address must be the arm's serial port"):
        check_port("")


@pytest.mark.parametrize(
    ("adapter", "backend", "module"),
    [
        ("open_duck", "bridge", "roboglot_open_duck.bridge"),
        ("toddlerbot", "bridge", "roboglot_toddlerbot.bridge"),
    ],
)
def test_a_token_variable_is_the_one_its_transport_reads(
    adapter: str, backend: str, module: str
) -> None:
    assert BLOCKS[adapter][backend].token_env == importlib.import_module(module).TOKEN_ENV


def test_a_body_that_takes_no_token_names_no_variable() -> None:
    takers = {("open_duck", "bridge"), ("toddlerbot", "bridge")}
    for adapter, blocks in BLOCKS.items():
        for backend, block in blocks.items():
            if (adapter, backend) not in takers:
                assert block.token_env is None, (adapter, backend)


def test_the_arm_says_before_any_check_that_a_connect_drops_its_torque_for_a_moment() -> None:
    """`roboglot robot list --probe`, like every connect, takes torque off every motor of the arm
    as it connects, and an arm holding itself up can drop: the README's table says so first."""
    assert "torque off every motor" in BLOCKS["lerobot"]["real"].caution
    assert "hold an arm" in BLOCKS["lerobot"]["real"].caution


def test_a_third_partys_connect_is_read_no_more_and_its_adapter_lists_as_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the page `roboglot ui` showed a third party's `CONNECT`, beside its address field, and
    the page went in 0.37.0. Nothing reads one now: a module that still declares one builds its
    row as before, with no connect block, and the `Connect` it builds at import, `docs` and all,
    still builds, since the class stays for the blocks of the eight Roboglot publishes."""
    block = Connect(
        address="a serial port",
        default=None,
        example="COM3",
        on_robot="nothing",
        docs="https://example.com/mybot#Roboglot",
    )
    module = SimpleNamespace(BACKENDS=("mock", "real"), CONNECT={"real": block})
    monkeypatch.setattr(factory, "_module", lambda _name: module)
    found = factory.info("mybot")
    assert found.backends == ("mock", "real")
    assert found.connect == {}, "a third party's block is read again, which nothing shows"
