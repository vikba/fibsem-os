"""The fluorescence microscope models fibsemOS supports.

A model states what is true of every unit of a product and that its driver cannot
ask the hardware for. A driver says which model each of its instruments carries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class FluorescenceModel:
    """One supported fluorescence microscope. Lengths are in metres."""

    name: str
    magnification: float
    numerical_aperture: float
    working_distance: float
    # An unbinned pixel at the sample, and the camera's unbinned frame in pixels.
    pixel_size: Tuple[float, float]
    resolution: Tuple[int, int]
    focus_position: float
    # Where the objective's own insert and retract put it.
    insert_position: float
    retract_position: float
    # The furthest a move may take the objective in.
    limit_position: float


MODELS: Dict[str, FluorescenceModel] = {
    # https://assets.thermofisher.com/TFS-Assets/MSD/Datasheets/arctis-cryo-plasma-fib-ds0384-en.pdf
    "arctis": FluorescenceModel(
        name="Arctis",
        magnification=100.0,
        numerical_aperture=0.75,
        working_distance=4e-3,
        pixel_size=(2.74822695035461e-08, 2.74822695035461e-08),
        resolution=(4512, 4512),
        focus_position=8.0e-3,
        insert_position=6.0e-3,
        retract_position=-12.0e-3,
        limit_position=8.6e-3,
    ),
    # https://assets.thermofisher.com/TFS-Assets/MSD/Datasheets/iflm-correlative-system-ds0499.pdf
    # The objective's positions were read on an Aquilos 2; the limit is the focus
    # drive's own. Provisional until measured: the insert position (taken as the
    # retract position), the resolution (the sensor's) and the pixel size (the
    # sensor's 2.74 um pixel over the nominal 20x).
    "iflm": FluorescenceModel(
        name="iFLM",
        magnification=20.0,
        numerical_aperture=0.7,
        working_distance=1.3e-3,
        pixel_size=(1.37e-07, 1.37e-07),
        resolution=(4504, 4504),
        focus_position=3.0e-3,
        insert_position=0.0,
        retract_position=0.0,
        limit_position=3.75e-3,
    ),
}
