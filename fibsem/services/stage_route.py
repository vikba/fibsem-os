"""The steps of a stage move, listed before anything moves.

`RouteStep` is one step. `device_legs` lists the moves of a travel between devices,
for `StageMovement._route`, and `stage_trip.take_route` makes them. `absolute_route`
lists the steps `StageMovement.safe_absolute_stage_movement` takes, from the same
pieces it moves by: `_route` for a travel between devices, `_rotation_steps` for the tilt and
rotation before a move, and the refusals each makes before anything moves. So a
confirmation can't list a route the stage doesn't take.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, cast

import numpy as np

from fibsem.structures.settings import FibsemStagePosition
from fibsem.structures.system import BEAMS_STAGE_DEVICE, DEVICE_AXES

if TYPE_CHECKING:
    from fibsem.services.stage_movement import StageMovement


@dataclass
class RouteStep:
    """One step of a stage route, with where it ends.

    ``step`` is retract, unlink, lower, turn, travel, raise, link or insert
    (`StageMovement.move_to_device`), or tilt, rotate or move
    (`StageMovement.safe_absolute_stage_movement`). A retract or insert carries the
    objective's z there (None where the driver can't say); a turn its orientation, r
    and t; a travel the device it goes to and its translation; a lower or raise its
    translation, z alone, and the device whose height it ends at; a tilt its t and a
    rotate its r. ``position`` is the stage position the step ends at, where it is
    known; for a tilt or rotate, the one axis it moves.
    """

    step: str
    objective_z: Optional[float] = None
    moves_objective: bool = True
    orientation: Optional[str] = None
    r: Optional[float] = None
    t: Optional[float] = None
    device: Optional[str] = None
    translation: Optional[FibsemStagePosition] = None
    position: Optional[FibsemStagePosition] = None

    @property
    def text(self) -> str:
        """The step as an operator reads it in a confirmation."""
        if self.step in ("retract", "insert"):
            verb = "Retract" if self.step == "retract" else "Insert"
            z = "" if self.objective_z is None else f" to z = {_mm(self.objective_z)}"
            return f"{verb} the objective{z}"
        if self.step == "turn":
            pose = ", ".join(
                f"{name} = {np.degrees(value):.1f}°"
                for name, value in (("r", self.r), ("t", self.t))
                if value is not None
            )
            return f"Turn to the {self.orientation} orientation at the beams ({pose})"
        if self.step == "tilt":
            return "Tilt flat (t = 0.0°) before the large rotation"
        if self.step == "rotate":
            return f"Rotate to r = {np.degrees(cast(float, self.r)):.1f}°"
        if self.step == "move":
            return f"Move to {cast(Any, self.position).pretty}"
        if self.step in ("unlink", "link"):
            joint = "to" if self.step == "link" else "from"
            return (
                f"{self.step.capitalize()} the stage's z {joint} the working distance"
            )
        if self.step in ("lower", "raise"):
            text = f"{self.step.capitalize()} the stage {_mm(abs(self._height()))}"
            if self.position is not None and self.position.z is not None:
                text += f", to z = {_mm(self.position.z)}"
            return text
        place = (
            "back to the beams"
            if self.device == BEAMS_STAGE_DEVICE
            else f"to the {self.device}"
        )
        legs = [
            getattr(self.translation, axis)
            for axis in DEVICE_AXES
            if getattr(self.translation, axis) is not None
        ]
        text = f"Travel {float(np.hypot.reduce(legs)) * 1e3:.1f} mm {place}"
        if self.position is not None:
            text += ", to " + ", ".join(
                f"{axis} = {_mm(getattr(self.position, axis))}"
                for axis in DEVICE_AXES
                if getattr(self.position, axis) is not None
            )
        return text

    def _height(self) -> float:
        """The z a lower or raise step moves by."""
        return cast(float, cast(Any, self.translation).z)

    def to_dict(self) -> Dict[str, Any]:
        values: Dict[str, Any] = {"step": self.step, "text": self.text}
        if self.step in ("retract", "insert"):
            values["objective_z"] = self.objective_z
        if self.step == "turn":
            values.update(orientation=self.orientation, r=self.r, t=self.t)
        if self.step in ("tilt", "rotate"):
            values.update(r=self.r, t=self.t)
        if self.step == "travel":
            translation = cast(Any, self.translation)  # a travel step has one
            values.update(device=self.device, translation=translation.to_dict())
        if self.step in ("lower", "raise"):
            values["translation"] = cast(Any, self.translation).to_dict()
        if self.position is not None:
            values["position"] = self.position.to_dict()
        return values


def _mm(metres: float) -> str:
    return f"{metres * 1e3:.3f} mm"


def route_lines(steps: List[Dict[str, Any]]) -> List[str]:
    """A plan's steps as numbered lines for an operator. A retract with the
    objective already out from an earlier one is left out: the move asks again,
    and nothing moves."""
    texts: List[str] = []
    out = False
    for step in steps:
        kind = step.get("step") if isinstance(step, dict) else None
        if kind == "retract" and out:
            continue
        out = (out or kind == "retract") and kind != "insert"
        text = step.get("text") if isinstance(step, dict) else None
        if text:
            texts.append(text)
    return [f"{i}. {text}" for i, text in enumerate(texts, 1)]


def retract_step(movement: "StageMovement") -> RouteStep:
    """The objective out, before the stage moves; nothing moves without an FM."""
    fm = movement._fm_device()
    return RouteStep(
        "retract",
        objective_z=None if fm is None else movement._objective().retract_position,
        moves_objective=fm is not None,
    )


def device_legs(
    movement: "StageMovement",
    source: str,
    device: str,
    start: Optional[FibsemStagePosition],
    orientation: Optional[str] = None,
    at_the_beams: Optional[FibsemStagePosition] = None,
) -> List[RouteStep]:
    """The moves of a route from *source* to *device*: the objective out, then the
    travel, through a turn at the beams to *orientation* where the pose changes,
    arriving at *at_the_beams* where that is known.

    Where the stage travels to the FM, a change of height is a step of its own: the
    stage lowers before it turns or travels and rises after, so both happen at the
    route's lowest height. Where the FM is a pose there is no travel to keep the
    height out of, and a translation's z stays in it.

    A linked stage is unlinked before its height changes, and linked again where the
    way back ends in the SEM pose at the beams.
    """
    beams = BEAMS_STAGE_DEVICE
    via = [source, device] if orientation is None else [source, beams, device]
    travels = [movement._device_translation(a, b) for a, b in zip(via, via[1:])]
    # The height at each place on the way, from the height the stage starts at.
    heights = [0.0]
    for travel in travels:
        if movement.fm_is_a_pose():
            heights.append(heights[-1])
            continue
        heights.append(heights[-1] + (travel.z or 0.0))
        travel.z = None
    low = min(heights)

    steps = [retract_step(movement)]
    here = start
    unlinks = any(height != low for height in heights) and bool(movement._linked())
    if unlinks:
        steps.append(RouteStep("unlink", moves_objective=False))
    if low < 0:
        steps.append(_height_step(low, here, via[heights.index(low)]))
        here = steps[-1].position
    for leg, (target, travel) in enumerate(zip(via[1:], travels)):
        if orientation is not None and leg == 1:
            # The conversion put the turn at the beams' height: it is made at the low.
            if at_the_beams is not None and low != heights[1]:
                lowered = FibsemStagePosition(z=low - heights[1])
                at_the_beams = at_the_beams + lowered
            pose = movement.orientation(orientation)
            steps.append(
                RouteStep(
                    "turn",
                    orientation=orientation,
                    position=at_the_beams,
                    r=pose.r,
                    t=pose.t,
                )
            )
            here = at_the_beams
        if any(getattr(travel, axis) for axis in DEVICE_AXES):
            ends = None if here is None else here + travel
            steps.append(
                RouteStep("travel", device=target, translation=travel, position=ends)
            )
            here = ends
    if heights[-1] > low:
        steps.append(_height_step(heights[-1] - low, here, device))
    if device == beams and (unlinks or movement._trips.relink):
        if orientation is None and start is not None:
            orientation = movement.stage_orientation(start)
        if orientation == "SEM":
            steps.append(RouteStep("link", moves_objective=False))
    return steps


def _height_step(
    change: float, start: Optional[FibsemStagePosition], device: str
) -> RouteStep:
    """The stage lowered or raised by *change* to *device*'s height, from *start*
    where it is known."""
    move = FibsemStagePosition(z=change)
    return RouteStep(
        "lower" if change < 0 else "raise",
        device=device,
        translation=move,
        position=None if start is None else start + move,
    )


def absolute_route(
    movement: "StageMovement", target: FibsemStagePosition
) -> List[RouteStep]:
    """The steps `safe_absolute_stage_movement` takes to *target*, in order, from
    where the stage is now. Refuses what it refuses before anything moves."""
    start = movement._position()
    crossing = movement._device_crossing(target, start)
    if crossing is None:
        return _direct(movement, target, start)
    source, device = crossing
    movement._trips.refuse_unfinished(source, start)
    beams = BEAMS_STAGE_DEVICE
    steps: List[RouteStep] = []
    here = start
    if source != beams:
        leg = movement._route(beams, None, start=here)
        steps += leg
        here = _ends(leg, here)
    if device == beams:
        return steps + _direct(movement, target, here)
    steps.append(retract_step(movement))
    at_the_beams = movement.target_position(target, target_device=beams)
    steps += _direct(movement, at_the_beams, here)
    leg = movement._route(device, None, start=at_the_beams)
    return steps + leg + _direct(movement, target, _ends(leg, at_the_beams))


def _direct(
    movement: "StageMovement",
    target: FibsemStagePosition,
    here: FibsemStagePosition,
) -> List[RouteStep]:
    """A move with no travel between devices: the refusal, the tilt and rotation
    before it, then the move."""
    movement._refuse_rotation_at_the_fm(target, here)
    move = RouteStep("move", moves_objective=False, position=target)
    return movement._rotation_steps(target, here) + [move]


def _ends(steps: List[RouteStep], start: FibsemStagePosition) -> FibsemStagePosition:
    """Where the last step that says so ends, else *start*."""
    ends: Optional[FibsemStagePosition] = next(
        (step.position for step in reversed(steps) if step.position is not None),
        None,
    )
    return start if ends is None else ends
