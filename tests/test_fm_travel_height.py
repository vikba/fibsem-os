"""An offset FM that images lower than the beams: the stage lowers before it turns or
travels and rises after, so both happen at the route's lowest height. On the offset
simulator, whose FM entry is given a height."""

import os
from dataclasses import replace

import numpy as np
import pytest

import fibsem.config as cfg
from fibsem import utils
from fibsem.structures.settings import FibsemStagePosition
from fibsem.structures.system import DeviceCalibration, InsertableDeviceState

IFLM_CONFIG = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-iflm-configuration.yaml")
ARCTIS_CONFIG = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-arctis-configuration.yaml")

WORKING_Z = 31.592e-3
TRAVEL = {"x": 47.865e-3, "y": -2.480e-3}
LOWER = -4.793e-3


def _microscope(height: float = LOWER, linked: bool = False):
    """The offset simulator at its working height, the FM *height* from the beams."""
    microscope, _ = utils.setup_session(config_path=IFLM_CONFIG)
    stage = microscope.system.stage
    stage.devices["FM"] = replace(
        stage.devices["FM"],
        offset=FibsemStagePosition(**TRAVEL, z=height),
        range=FibsemStagePosition(x=20e-3, y=20e-3),
    )
    beams = FibsemStagePosition(x=0.0, y=0.0, z=WORKING_Z)
    stage.device_calibration = DeviceCalibration(
        fibsem=beams, fm=beams + FibsemStagePosition(**TRAVEL, z=height)
    )
    microscope.stage.move_absolute(FibsemStagePosition(z=WORKING_Z))
    microscope.stage_movement.move_to_orientation("SEM")
    microscope.stage.sim_linked = linked
    return microscope


@pytest.fixture
def microscope():
    return _microscope()


def _commands(microscope):
    """Each raw stage move made from here on, as (kind, the axes it set)."""
    made = []
    stage = microscope.stage
    for kind in ("absolute", "relative"):
        move = getattr(stage, f"move_{kind}")

        def record(position, kind=kind, move=move):
            axes = {a: v for a, v in position.to_dict().items() if a in "xyzrt" and v}
            made.append((kind, axes))
            return move(position)

        setattr(stage, f"move_{kind}", record)
    return made


def _steps(plan):
    return [step["step"] for step in plan]


def test_the_stage_lowers_before_it_turns_and_travels(microscope):
    plan = microscope.stage_movement.plan_move_to_device("FM")
    assert _steps(plan) == ["retract", "lower", "turn", "travel", "insert"]
    lower, turn, travel = plan[1:4]
    assert lower["translation"]["z"] == pytest.approx(LOWER)
    assert lower["position"]["z"] == pytest.approx(WORKING_Z + LOWER)
    # The turn and the travel are made at the lowered height, and neither changes it.
    assert turn["position"]["z"] == pytest.approx(WORKING_Z + LOWER)
    assert travel["translation"]["z"] is None
    assert travel["position"]["z"] == pytest.approx(WORKING_Z + LOWER)


def test_from_the_fib_pose_it_lowers_then_travels(microscope):
    movement = microscope.stage_movement
    movement.move_to_orientation("FIB")
    assert _steps(movement.plan_move_to_device("FM")) == [
        "retract",
        "lower",
        "travel",
        "insert",
    ]


def test_the_stage_rises_last_on_the_way_back(microscope):
    movement = microscope.stage_movement
    movement.move_to_device("FM")
    assert _steps(movement.plan_move_to_device("FIBSEM")) == [
        "retract",
        "travel",
        "raise",
    ]
    back = movement.plan_move_to_device("FIBSEM", "SEM")
    assert _steps(back) == ["retract", "travel", "turn", "raise"]
    assert back[2]["position"]["z"] == pytest.approx(WORKING_Z + LOWER)
    assert back[3]["position"]["z"] == pytest.approx(WORKING_Z)


def test_the_moves_are_made_in_the_order_planned(microscope):
    movement = microscope.stage_movement
    made = _commands(microscope)
    movement.move_to_device("FM")

    assert made[0] == ("relative", {"z": pytest.approx(LOWER)})
    # The turn: tilt flat and rotate, then the converted position, all lowered.
    assert all(kind == "absolute" for kind, _ in made[1:-1])
    assert made[-2][1]["z"] == pytest.approx(WORKING_Z + LOWER)
    assert made[-1] == (
        "relative",
        {"x": pytest.approx(TRAVEL["x"]), "y": pytest.approx(TRAVEL["y"])},
    )

    position = microscope.stage.position.get_value()
    assert position.z == pytest.approx(WORKING_Z + LOWER)
    assert movement.current_device() == "FM"
    assert microscope.fm.objective.state is InsertableDeviceState.INSERTED

    del made[:]
    movement.move_to_device("FIBSEM")
    assert made == [
        (
            "relative",
            {"x": pytest.approx(-TRAVEL["x"]), "y": pytest.approx(-TRAVEL["y"])},
        ),
        ("relative", {"z": pytest.approx(-LOWER)}),
    ]
    assert microscope.stage.position.get_value().z == pytest.approx(WORKING_Z)
    assert movement.current_device() == "FIBSEM"


def test_the_stage_ends_where_one_move_would_have_put_it(microscope):
    """The height is a step of its own, and the arrival is the travel's all the same."""
    movement = microscope.stage_movement
    start = microscope.stage.position.get_value()
    expected = movement.target_position(start, "FIB", target_device="FM")
    movement.move_to_device("FM")
    arrived = microscope.stage.position.get_value()
    for axis in ("x", "y", "z"):
        assert getattr(arrived, axis) == pytest.approx(getattr(expected, axis)), axis
    assert expected.z == pytest.approx(WORKING_Z + LOWER)


def test_an_fm_that_images_higher_is_risen_to_last():
    microscope = _microscope(height=-LOWER)
    movement = microscope.stage_movement
    out = movement.plan_move_to_device("FM")
    assert _steps(out) == ["retract", "turn", "travel", "raise", "insert"]
    assert out[1]["position"]["z"] == pytest.approx(WORKING_Z)
    movement.move_to_device("FM")
    assert _steps(movement.plan_move_to_device("FIBSEM", "SEM")) == [
        "retract",
        "lower",
        "travel",
        "turn",
    ]


def test_each_height_step_reads_with_its_values(microscope):
    movement = microscope.stage_movement
    lines = [step["text"] for step in movement.plan_move_to_device("FM")]
    assert lines[1] == "Lower the stage 4.793 mm, to z = 26.799 mm"
    assert lines[3] == (
        "Travel 47.9 mm to the FM, to x = 47.865 mm, y = -2.480 mm, z = 26.799 mm"
    )
    movement.move_to_device("FM")
    back = [step["text"] for step in movement.plan_move_to_device("FIBSEM")]
    assert back[-1] == "Raise the stage 4.793 mm, to z = 31.592 mm"


def test_the_stage_is_at_a_device_at_any_height(microscope):
    """The height is travelled by, and says nothing of which device the stage is at."""
    movement = microscope.stage_movement
    at_the_beams = microscope.stage.position.get_value()
    assert movement.current_device(at_the_beams) == "FIBSEM"
    under_the_objective = at_the_beams + FibsemStagePosition(**TRAVEL)
    for z in (0.0, WORKING_Z + LOWER, WORKING_Z):
        under_the_objective.z = z
        assert movement.is_at_device("FM", under_the_objective)


def test_an_fm_that_states_no_height_travels_as_before():
    microscope, _ = utils.setup_session(config_path=IFLM_CONFIG)
    movement = microscope.stage_movement
    movement.move_to_orientation("SEM")
    assert movement._device_translation("FIBSEM", "FM").z is None
    assert _steps(movement.plan_move_to_device("FM")) == [
        "retract",
        "turn",
        "travel",
        "insert",
    ]


def test_a_compustage_keeps_a_stated_z_out_of_its_flip():
    """Where the FM is a pose there is no travel to lower before."""
    microscope, _ = utils.setup_session(config_path=ARCTIS_CONFIG)
    stage = microscope.system.stage
    stage.devices["FM"] = replace(
        stage.devices["FM"], offset=FibsemStagePosition(x=50e-6, y=-30e-6, z=1e-3)
    )
    movement = microscope.stage_movement
    assert movement._device_translation("FIBSEM", "FM").z is None
    kinds = _steps(movement.plan_move_to_device("FM"))
    assert "lower" not in kinds and "raise" not in kinds
    assert np.isfinite(microscope.stage.position.get_value().z)
