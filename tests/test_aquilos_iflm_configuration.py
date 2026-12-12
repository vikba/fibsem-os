"""The Aquilos 2 + iFLM example: its FM entry, and its geometry driven on the
simulator in place of AutoScript."""

import copy
import os

import pytest
import yaml

import fibsem.config as cfg
from fibsem import utils
from fibsem.codec.upgrades.configuration import upgrade
from fibsem.structures.system import InsertableDeviceState, MicroscopeSettings

AQUILOS = os.path.join(cfg.SHIPPED_CONFIG_PATH, "tfs-aquilos2-configuration.yaml")
AQUILOS_IFLM = os.path.join(
    cfg.SHIPPED_CONFIG_PATH, "tfs-aquilos2-iflm-configuration.yaml"
)
OFFSET = {"x": 47.865e-3, "y": -2.480e-3, "z": -4.793e-3}
WORKING_Z = 31.592e-3


def _load(path: str = AQUILOS_IFLM) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _fm_entry(data: dict) -> dict:
    return next(d for d in data["hardware"]["devices"] if d["name"] == "fm")


def test_it_is_the_aquilos_configuration_with_an_fm():
    plain, with_fm = _load(AQUILOS), _load()
    del with_fm["hardware"]["devices"][-1]
    plain["info"]["name"] = with_fm["info"]["name"]
    assert with_fm == plain


def test_the_fm_is_the_microscopes_own_and_images_in_the_fib_pose():
    system = MicroscopeSettings.from_dict(upgrade(_load())).system
    assert system.fm.enabled is True
    # Driven through AutoScript with the beams: no driver or server of its own.
    assert system.fm.driver is None and system.fm.remote is None
    fm = system.stage.devices["FM"]
    assert (fm.offset.x, fm.offset.y, fm.offset.z) == tuple(OFFSET.values())
    assert fm.available_orientations == ["FIB"]
    # The window must cover y too, or the FM is lost off-centre in y.
    assert fm.range.x and fm.range.y


@pytest.fixture
def microscope(tmp_path):
    """The example on the simulator: Demo beams and FM in place of AutoScript, the
    nominal origins saved as calibrated, the stage at a working height."""
    data = copy.deepcopy(_load())
    data["info"]["manufacturer"] = "Demo"
    data["calibration"]["devices"] = {
        "fibsem": {"origin": {"x": 0.0, "y": 0.0, "z": 0.0}},
        "fm": {"origin": dict(_fm_entry(data)["offset"])},
        "holder": None,
    }
    data["sim"] = {"is_compustage": False, "has_fm": True}
    path = tmp_path / "aquilos-iflm-sim.yaml"
    path.write_text(yaml.safe_dump(data))
    microscope, _ = utils.setup_session(config_path=str(path))
    microscope.stage.move_absolute(
        type(microscope.stage.position.get_value())(z=WORKING_Z)
    )
    microscope.stage_movement.move_to_orientation("SEM")
    return microscope


def test_the_stage_lowers_turns_then_travels_to_the_fm(microscope):
    movement = microscope.stage_movement
    plan = movement.plan_move_to_device("FM")
    assert [step["step"] for step in plan] == [
        "retract",
        "lower",
        "turn",
        "travel",
        "insert",
    ]
    turned = plan[2]["position"]

    movement.move_to_device("FM")
    at_fm = microscope.stage.position.get_value()
    assert at_fm.x - turned["x"] == pytest.approx(OFFSET["x"], abs=1e-9)
    assert at_fm.y - turned["y"] == pytest.approx(OFFSET["y"], abs=1e-9)
    assert at_fm.z == pytest.approx(WORKING_Z + OFFSET["z"], abs=1e-9)
    assert movement.current_device() == "FM"
    assert microscope.fm.objective.state is InsertableDeviceState.INSERTED


def test_the_stage_rises_last_on_the_way_back(microscope):
    movement = microscope.stage_movement
    movement.move_to_device("FM")
    back = movement.plan_move_to_device("FIBSEM", "SEM")
    assert [step["step"] for step in back] == ["retract", "travel", "turn", "raise"]
    movement.move_to_device("FIBSEM", "SEM")
    assert microscope.stage.position.get_value().z == pytest.approx(WORKING_Z)
    assert movement.current_device() == "FIBSEM"
    assert microscope.fm.objective.state is InsertableDeviceState.RETRACTED
