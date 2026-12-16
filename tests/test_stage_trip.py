"""A travel between devices at different heights that links, or is cut short: the
stage is unlinked around it, and a route that stopped part-way can't be taken again
from the wrong height. On the offset simulator, its FM entry given a height."""

import pytest

from fibsem.services.stage_trip import OPEN_TRIP, TripRecord
from fibsem.session_state import session_state_for
from fibsem.structures.settings import FibsemStagePosition
from fibsem.structures.system import InsertableDeviceState
from tests.test_fm_travel_height import LOWER, WORKING_Z, _microscope, _steps


@pytest.fixture(autouse=True)
def own_session_state(tmp_path, monkeypatch):
    """Each test's open trip, kept apart from the others'."""
    monkeypatch.setattr("fibsem.session_state.SESSION_STATE_DIRECTORY", str(tmp_path))


@pytest.fixture(params=[LOWER, -LOWER], ids=["fm-lower", "fm-higher"])
def microscope(request):
    return _microscope(height=request.param)


def _z(microscope) -> float:
    return microscope.stage.position.get_value().z


def _restarted(microscope) -> TripRecord:
    """The record as a new session reads it."""
    record = TripRecord(microscope.stage_movement)
    microscope.stage_movement._trips = record
    return record


class Stopped(RuntimeError):
    pass


def _stop_at(microscope, monkeypatch, number: int):
    """Let *number* raw stage moves through, then fail every one until the returned
    function is called."""
    stage = microscope.stage
    left = [number]
    with monkeypatch.context() as patch:
        for name in ("_move_absolute", "_move_relative"):
            move = getattr(stage, name)

            def stopping(position, move=move):
                if left[0] == 0:
                    raise Stopped()
                left[0] -= 1
                return move(position)

            patch.setattr(stage, name, stopping)
        yield


# -- the link --------------------------------------------------------------------------


def test_a_linked_stage_is_unlinked_before_its_height_changes():
    microscope = _microscope(linked=True)
    plan = microscope.stage_movement.plan_move_to_device("FM")
    assert _steps(plan) == ["retract", "unlink", "lower", "turn", "travel", "insert"]
    assert plan[1]["text"] == "Unlink the stage's z from the working distance"
    assert microscope.stage.sim_linked  # planning changes nothing
    microscope.stage_movement.move_to_device("FM")
    assert not microscope.stage.sim_linked


def test_the_way_back_to_sem_links_it_again_last():
    microscope = _microscope(linked=True)
    movement = microscope.stage_movement
    movement.move_to_device("FM")
    plan = movement.plan_move_to_device("FIBSEM", "SEM")
    assert _steps(plan) == ["retract", "travel", "turn", "raise", "link"]
    movement.move_to_device("FIBSEM", "SEM")
    assert microscope.stage.sim_linked


def test_the_way_back_to_fib_leaves_it_unlinked():
    microscope = _microscope(linked=True)
    movement = microscope.stage_movement
    movement.move_to_device("FM")
    assert "link" not in _steps(movement.plan_move_to_device("FIBSEM"))
    movement.move_to_device("FIBSEM")
    assert not microscope.stage.sim_linked


def test_a_stage_that_was_not_linked_is_not_linked_after():
    microscope = _microscope(linked=False)
    movement = microscope.stage_movement
    movement.move_to_device("FM")
    assert "link" not in _steps(movement.plan_move_to_device("FIBSEM", "SEM"))


def test_a_travel_at_one_height_keeps_the_link_and_no_record():
    microscope = _microscope(height=0.0, linked=True)
    movement = microscope.stage_movement
    movement.move_to_device("FM")
    assert microscope.stage.sim_linked
    assert movement._trips.open is None


def test_a_link_that_fails_does_not_fail_the_travel(monkeypatch):
    microscope = _microscope(linked=True)
    movement = microscope.stage_movement
    movement.move_to_device("FM")

    def fail():
        raise RuntimeError("no focus")

    monkeypatch.setattr(microscope.stage, "_link", fail)
    movement.move_to_device("FIBSEM", "SEM")
    assert movement.current_device() == "FIBSEM"
    assert movement._trips.open is None


# -- a route cut short -----------------------------------------------------------------


def test_a_round_trip_leaves_nothing_open(microscope):
    movement = microscope.stage_movement
    movement.move_to_device("FM")
    assert movement._trips.open.level == "FM"
    movement.move_to_device("FIBSEM", "SEM")
    assert movement._trips.open is None
    assert session_state_for(microscope).load_section(OPEN_TRIP) is None
    assert _z(microscope) == pytest.approx(WORKING_Z)


@pytest.mark.parametrize("restart", [False, True], ids=["same-session", "restarted"])
@pytest.mark.parametrize("way", ["out", "back"])
def test_wherever_it_stops_the_height_is_never_changed_twice(
    microscope, monkeypatch, way, restart
):
    """Stopped at each stage move in turn, then asked for again: either it finishes at
    the right height, or it refuses until the stage is put back to the height it
    names."""
    movement = microscope.stage_movement
    start = microscope.stage.position.get_value()
    fm_z = WORKING_Z + movement._device_translation("FIBSEM", "FM").z
    refusals = 0
    stopped = True
    number = 0
    while stopped:
        # From the beginning each time, with no trip open.
        microscope.fm.objective.retract()
        microscope.stage.move_absolute(start)
        movement._trips.close()
        if way == "back":
            movement.move_to_device("FM")
        target = ("FM",) if way == "out" else ("FIBSEM", "SEM")
        stop = _stop_at(microscope, monkeypatch, number)
        next(stop)
        try:
            movement.move_to_device(*target)
            stopped = False
        except Stopped:
            pass
        next(stop, None)
        number += 1
        if restart:
            _restarted(microscope)

        try:
            movement.move_to_device(*target)
        except ValueError as e:
            refusals += 1
            assert "did not finish" in str(e)
            # A plan refuses as the move does, and nothing moved.
            with pytest.raises(ValueError, match="did not finish"):
                movement.plan_move_to_device(*target)
            at = movement.current_device()
            z = {"FIBSEM": WORKING_Z, "FM": fm_z}[at]
            assert f"z = {z * 1e3:.3f} mm" in str(e)
            movement.move_absolute(FibsemStagePosition(z=z))
            movement.move_to_device(*target)
        expected = fm_z if way == "out" else WORKING_Z
        assert _z(microscope) == pytest.approx(expected), number
        assert movement.current_device() == target[0]
    assert number > 3 and refusals


def test_a_saved_position_at_the_other_device_is_refused_too(monkeypatch):
    microscope = _microscope()
    movement = microscope.stage_movement
    at_the_fm = movement.to_device(microscope.stage.position.get_value(), "FM")
    stop = _stop_at(microscope, monkeypatch, 1)
    next(stop)
    with pytest.raises(Stopped):
        movement.move_to_device("FM")
    next(stop, None)
    before = microscope.stage.position.get_value()
    for ask in (movement.safe_absolute_stage_movement, movement.plan_absolute_move):
        with pytest.raises(ValueError, match="did not finish"):
            ask(at_the_fm)
    assert microscope.stage.position.get_value() == before


def test_carried_back_by_hand_at_the_fms_height_is_unfinished():
    microscope = _microscope()
    movement = microscope.stage_movement
    movement.move_to_device("FM")
    microscope.fm.objective.retract()
    assert microscope.fm.objective.state is InsertableDeviceState.RETRACTED
    movement.move_absolute(FibsemStagePosition(x=0.0, y=0.0))
    with pytest.raises(ValueError, match="did not finish"):
        movement.move_to_device("FM")


# -- a restart -------------------------------------------------------------------------


def test_a_restart_at_the_fm_still_links_on_the_way_back():
    microscope = _microscope(linked=True)
    movement = microscope.stage_movement
    movement.move_to_device("FM")
    _restarted(microscope)
    movement.move_to_device("FIBSEM", "SEM")
    assert microscope.stage.sim_linked


def test_a_record_the_stage_has_left_is_dropped():
    """Other software moved the stage meanwhile: it is at neither height."""
    microscope = _microscope()
    movement = microscope.stage_movement
    movement.move_to_device("FM")
    microscope.stage.move_absolute(FibsemStagePosition(x=0.0, y=0.0, z=20.0e-3))
    assert _restarted(microscope).open is None
    assert movement.plan_move_to_device("FM")


def test_a_record_that_cannot_be_read_is_ignored():
    microscope = _microscope()
    session_state_for(microscope, writable=True).save_section(OPEN_TRIP, {"a": 1})
    assert _restarted(microscope).open is None
