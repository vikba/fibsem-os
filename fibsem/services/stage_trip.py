"""Making a planned route between devices, and what is remembered of one cut short.

`take_route` makes the steps `stage_route` planned. Where the devices are at different
heights it keeps an `OpenTrip` meanwhile: a route's heights are relative, so a route
that stopped after lowering and was asked for again would lower the stage twice. The
trip is open until the stage is back at the beams, and is kept in the session state,
so a restart in between does not forget it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, cast

from fibsem.codec import decode
from fibsem.services.stage_route import RouteStep
from fibsem.structures.settings import FibsemStagePosition
from fibsem.structures.system import BEAMS_STAGE_DEVICE

if TYPE_CHECKING:
    from fibsem.services.stage_movement import StageMovement

logger = logging.getLogger(__name__)

OPEN_TRIP = "stage.open_trip"
"""The session state section the open trip is kept in."""

HEIGHT_TOLERANCE = 0.5e-3
"""How near a device's height, in metres, the stage counts as put back to it: an
operator refocuses there."""


@dataclass
class OpenTrip:
    """A trip between devices at different heights, until the stage is back at the
    beams."""

    heights: Dict[str, float]
    """The stage z at each device on the way, in metres."""
    level: Optional[str]
    """The device whose height the stage is at; None while the height changes."""
    relink: bool = False
    """Whether the stage was linked before it, so the way back links it again."""

    def is_level(self, device: str, z: float) -> bool:
        """Is the stage at *device*'s height: brought there by the route, or put back
        to it since?"""
        if self.level == device or device not in self.heights:
            return True
        return self._near(device, z)

    def _near(self, device: str, z: float) -> bool:
        apart = max(self.heights.values()) - min(self.heights.values())
        return abs(z - self.heights[device]) <= min(HEIGHT_TOLERANCE, apart / 2)


class TripRecord:
    """The open trip of one `StageMovement`, or None."""

    def __init__(self, movement: "StageMovement"):
        self._movement = movement
        self._open: Optional[OpenTrip] = None
        self._loaded = False

    @property
    def open(self) -> Optional[OpenTrip]:
        if not self._loaded:
            self._loaded = True
            self._open = self._load()
        return self._open

    @property
    def relink(self) -> bool:
        return self.open is not None and self.open.relink

    def refuse_unfinished(self, device: str, position: FibsemStagePosition) -> None:
        """Refuse to set out from *device* at the height a route that was cut short
        left the stage at."""
        trip = self.open
        if trip is None or trip.is_level(device, cast(float, position.z)):
            return
        raise ValueError(
            f"The last travel between devices did not finish: the stage is at the "
            f"{device}, but not at its height there. Check the chamber, move the stage "
            f"to z = {trip.heights[device] * 1e3:.3f} mm (it is at "
            f"{cast(float, position.z) * 1e3:.3f} mm), then travel again."
        )

    def begin(self, heights: Dict[str, float], level: str) -> None:
        """A route between devices at *heights* sets out from *level*."""
        self._keep(OpenTrip(heights=heights, level=level, relink=self.relink))

    def at_level(self, device: Optional[str]) -> None:
        """The stage is at *device*'s height, or (None) on the way to another."""
        if self.open is not None:
            self.open.level = device
            self._keep(self.open)

    def unlinked(self) -> None:
        if self.open is not None:
            self.open.relink = True
            self._keep(self.open)

    def close(self) -> None:
        if self.open is not None:
            self._keep(None)

    def _keep(self, trip: Optional[OpenTrip]) -> None:
        self._open, self._loaded = trip, True
        self._movement._saved_state(writable=True).save_section(OPEN_TRIP, trip)

    def _load(self) -> Optional[OpenTrip]:
        """The trip an earlier session left open. One the stage has plainly left since,
        moved by other software, is dropped: the stage is at neither device's height."""
        data = self._movement._saved_state().load_section(OPEN_TRIP)
        if not data:
            return None
        try:
            trip = decode(OpenTrip, data)
        except Exception as e:
            logger.warning(f"The last session's open stage trip could not be read: {e}")
            return None
        z = cast(float, self._movement._position().z)
        if trip.level is not None and not any(trip._near(d, z) for d in trip.heights):
            logger.warning(
                "The stage was moved since the last session left it travelling to a "
                f"device: {trip} is forgotten."
            )
            return None
        return trip


def take_route(movement: "StageMovement", device: str, steps: List[RouteStep]) -> None:
    """Make *steps*, the route to *device*, in order. One that fails ends the route
    where it is: nothing is undone, as what stopped it may still be in the way."""
    trips = movement._trips
    heights = _heights(movement, device, steps)
    if heights is not None:
        source = cast(str, movement.current_device())
        trips.begin(heights, source)
    for step in steps:
        if step.step in ("lower", "raise"):
            trips.at_level(None)
            _take(movement, device, step)
            trips.at_level(step.device)
        else:
            _take(movement, device, step)
            if step.step == "unlink":
                trips.unlinked()
    if device == BEAMS_STAGE_DEVICE:
        trips.close()


def _take(movement: "StageMovement", device: str, step: RouteStep) -> None:
    if step.step == "retract":
        movement._retract_objective_to_move(device)
    elif step.step in ("lower", "travel", "raise"):
        # Each carries its translation.
        movement._move_stage(cast(Any, step.translation), relative=True)
    elif step.step == "turn":
        if step.position is not None:
            movement.safe_absolute_stage_movement(step.position)
        else:
            movement.move_to_orientation(cast(str, step.orientation))
    elif step.step == "insert":
        movement._objective().insert()
    elif step.step == "unlink":
        movement.stage.unlink()
    elif step.step == "link":
        try:
            movement.stage.link()
        except Exception as e:
            # The stage has arrived: not linked is not a travel that failed.
            logger.warning(f"The stage could not be linked again: {e}")


def _heights(
    movement: "StageMovement", device: str, steps: List[RouteStep]
) -> Optional[Dict[str, float]]:
    """The stage z at each device *steps* passes, from where the stage is now, or None
    where they are all at one height."""
    if movement.fm_is_a_pose() or not any(step.step == "travel" for step in steps):
        return None
    position = movement._position()
    source = cast(str, movement.current_device(position))
    heights = {
        place: cast(float, position.z)
        + (movement._device_translation(source, place).z or 0.0)
        for place in (source, BEAMS_STAGE_DEVICE, device)
    }
    return heights if len(set(heights.values())) > 1 else None
