"""The supported fluorescence microscope models."""

from fibsem.drivers.autoscript.devices import AQUILOS, ARCTIS, FM_MODELS
from fibsem.fm.models import MODELS


def test_the_arctis_model_states_what_the_driver_held_as_constants():
    """The numbers the AutoScript driver used for every FM before models existed."""
    model = MODELS["arctis"]
    assert (model.magnification, model.numerical_aperture) == (100.0, 0.75)
    assert model.working_distance == 4e-3
    assert model.pixel_size == (2.74822695035461e-08, 2.74822695035461e-08)
    assert model.resolution == (4512, 4512)
    assert model.focus_position == 8.0e-3
    assert model.insert_position == 6.0e-3
    assert model.retract_position == -12.0e-3
    assert model.limit_position == 8.6e-3


def test_the_iflm_model_states_the_datasheet_and_what_was_read_on_an_aquilos():
    """Its insert position, resolution and pixel size are provisional."""
    model = MODELS["iflm"]
    assert (model.magnification, model.numerical_aperture) == (20.0, 0.7)
    assert model.working_distance == 1.3e-3
    assert model.pixel_size == (1.37e-07, 1.37e-07)
    assert model.resolution == (4504, 4504)
    assert model.focus_position == 3.0e-3
    assert model.insert_position == model.retract_position == 0.0
    assert model.limit_position == 3.75e-3
    assert model.focus_position < model.limit_position


def test_a_thermo_instrument_carries_a_model_that_exists():
    assert FM_MODELS == {ARCTIS: "arctis", AQUILOS: "iflm"}
    assert set(FM_MODELS.values()) <= set(MODELS)
