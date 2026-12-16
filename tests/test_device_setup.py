"""A device-only driver's guided setup: the devices it offers, the keys its entries
take, and what the wizard writes for them (gaps 8 and 10 of the plugin walkthrough)."""

import pytest

from fibsem import config as cfg
from fibsem import guided_setup as wizard
from fibsem import utils
from fibsem.devices.entries import (
    DeviceBuildError,
    ResolvedEntry,
    build_device_entries,
    resolve_system_devices,
)
from fibsem.drivers import registry
from fibsem.drivers.registry import (
    DeviceBuilder,
    DriverEntry,
    device_setup,
    device_setups,
    driver_setups,
    register_driver,
)
from fibsem.drivers.setup import SetupDevice, SetupKey
from fibsem.server.devices import configured_devices
from fibsem.structures.system import CONFIGURED_DEVICES, DeviceEntry, SystemSettings
from fibsem.utils import configuration_device

UNIT = SetupDevice(
    type="lock_in",
    label="Test lock-in",
    summary="A lock-in amplifier.",
    name="lockin",
    keys=(
        SetupKey("address", "127.0.0.1", "Address"),
        SetupKey("gain", 1.0),
        SetupKey("channels", 2),
        SetupKey("simulate", False),
    ),
    role=("electron", "detector"),
)

BUILT = []


def build_unit(entry, context):
    BUILT.append(dict(entry.options))
    return None


@pytest.fixture
def unit_driver():
    saved = dict(registry.DRIVER_PLUGINS.registered)
    register_driver(
        DriverEntry(
            "TestUnit",
            devices={"lock_in": DeviceBuilder(f"{__name__}:build_unit")},
            setup=f"{__name__}:UNIT",
        )
    )
    BUILT.clear()
    yield
    registry.DRIVER_PLUGINS.registered.clear()
    registry.DRIVER_PLUGINS.registered.update(saved)


def test_the_keys_fill_their_defaults_and_refuse_what_they_do_not_take():
    assert UNIT.options({"gain": 3}) == {
        "address": "127.0.0.1",
        "gain": 3.0,
        "channels": 2,
        "simulate": False,
    }
    with pytest.raises(ValueError, match=r"unknown keys .*\['port'\]"):
        UNIT.options({"port": 1})
    with pytest.raises(ValueError, match="'channels' takes a whole number"):
        UNIT.options({"channels": "two"})
    with pytest.raises(ValueError, match="'channels' takes a whole number"):
        UNIT.options({"channels": True})
    with pytest.raises(ValueError, match="'simulate' takes true or false"):
        UNIT.options({"simulate": 1})


def test_a_device_only_driver_offers_its_device_and_no_manufacturer(unit_driver):
    assert ("TestUnit", UNIT) in device_setups()
    assert "TestUnit" not in [name for name, _ in driver_setups()]
    assert device_setup("TestUnit", "lock_in") is UNIT
    assert device_setup("TestUnit", "stage") is None
    assert device_setup("NotInstalled", "lock_in") is None
    assert device_setup("Demo", "beam") is None


def _resolved(**options):
    entry = DeviceEntry.from_dict(
        {"name": "lockin", "type": "lock_in", "driver": "TestUnit", **options}
    )
    return ResolvedEntry(entry, "TestUnit")


def test_building_an_entry_checks_its_keys_first(unit_driver):
    build_device_entries([_resolved(gain=2)], None)
    assert BUILT == [
        {"address": "127.0.0.1", "gain": 2.0, "channels": 2, "simulate": False}
    ]
    with pytest.raises(DeviceBuildError, match="its keys are wrong: unknown keys"):
        build_device_entries([_resolved(required=True, port=7)], None)
    assert len(BUILT) == 1


# An entry fibsem reads keys of its own on, by device, and some it may state there.
SHARED_ENTRIES = {
    "fm": {
        "offset": {"x": 48.8e-3},
        "range": {"x": 20.0e-3},
        "orientations": ["FIB"],
        "objective_blocked_axes": ["t"],
        "mount_transform": "flip-x",
    },
    "stage": {"rotation_reference": 0.0, "milling_angle": 15.0},
    "ion": {"column_tilt": 52.0, "eucentric_height": 19.0e-3},
}


@pytest.fixture(params=SHARED_ENTRIES)
def shared_entry(request, monkeypatch):
    """A device whose entry fibsem reads too, as its configuration is read back, on a
    driver that declares two keys; and fibsem's keys on it."""
    name = request.param
    type_ = CONFIGURED_DEVICES[name]
    unit = SetupDevice(
        type=type_,
        label="Test unit",
        summary="A unit on its own controller.",
        name=name,
        keys=(SetupKey("address", "127.0.0.1"), SetupKey("gain", 1.0)),
    )
    monkeypatch.setattr(
        registry.DRIVER_PLUGINS, "registered", dict(registry.DRIVER_PLUGINS.registered)
    )
    monkeypatch.setitem(globals(), "SHARED_UNIT", unit)
    register_driver(
        DriverEntry(
            "SharedUnit",
            devices={type_: DeviceBuilder(f"{__name__}:build_unit")},
            setup=f"{__name__}:SHARED_UNIT",
        )
    )
    BUILT.clear()
    ours = SHARED_ENTRIES[name]

    def build(**keys):
        config = utils.load_yaml(cfg.DEFAULT_CONFIGURATION_PATH)
        entry = configuration_device(config, name, create=True)
        entry.clear()
        entry.update(name=name, type=type_, driver="SharedUnit", **ours, **keys)
        system = SystemSettings.from_dict(config)
        resolved = [r for r in resolve_system_devices(system, []) if r.name == name]
        build_device_entries(resolved, None)

    return build, ours


def test_fibsems_own_keys_are_not_the_drivers_to_declare(shared_entry):
    build, ours = shared_entry
    build(gain=2)
    (options,) = BUILT
    assert (options["address"], options["gain"]) == ("127.0.0.1", 2.0)
    assert {key: options[key] for key in ours} == ours


def test_a_drivers_wrong_key_beside_fibsems_is_named_alone(shared_entry):
    build, _ = shared_entry
    with pytest.raises(DeviceBuildError, match=r"unknown keys for a .*: \['gian'\]"):
        build(gian=2.0)
    with pytest.raises(DeviceBuildError, match="'gain' takes a number"):
        build(gain="high")
    assert BUILT == []


def test_a_device_server_checks_only_the_drivers_keys_too(unit_driver):
    """It reads its file's entries as they are, with no microscope's settings."""
    entry = {"name": "lockin", "type": "lock_in", "driver": "TestUnit"}
    position = {"offset": {"x": 1.0e-3}, "range": {"x": 1.0e-3}}
    configured_devices({"hardware": {"devices": [{**entry, **position, "gain": 2}]}})
    (options,) = BUILT
    assert options["gain"] == 2.0 and options["offset"] == position["offset"]


def test_the_wizard_writes_a_chosen_device_and_its_role(unit_driver):
    offered = wizard.get_offered_device("TestUnit:lock_in")
    assert offered is not None and offered.setup is UNIT

    choices = wizard.SetupChoices()
    choices.devices = {offered.key: wizard.DeviceChoice({"gain": 4.0})}
    config = wizard.build_configuration(choices)
    assert configuration_device(config, "lockin") == {
        "name": "lockin",
        "type": "lock_in",
        "driver": "TestUnit",
        "address": "127.0.0.1",
        "gain": 4.0,
        "channels": 2,
        "simulate": False,
    }
    assert configuration_device(config, "electron")["roles"] == {"detector": "lockin"}
    assert wizard.chosen_device_rows(choices) == [
        (
            "Test lock-in",
            "Address: 127.0.0.1, gain: 4.0, channels: 2, simulate: False; "
            "the detector of electron",
        )
    ]

    choices.devices = {offered.key: wizard.DeviceChoice(bind_role=False)}
    config = wizard.build_configuration(choices)
    assert "roles" not in configuration_device(config, "electron")


def test_a_device_no_longer_installed_is_left_out(unit_driver):
    choices = wizard.SetupChoices()
    choices.devices = {"Gone:lock_in": wizard.DeviceChoice()}
    config = wizard.build_configuration(choices)
    names = [entry["name"] for entry in config["hardware"]["devices"]]
    assert "lockin" not in names
