import numpy as np

from urban_shade.sensitivity import (
    _below_margin_test,
    _directional_anisotropy_metrics,
    _equivalence_test,
    bayer_multiscale_design,
    bayer_sensitivity_design,
)


def test_bayer_sensitivity_design_separates_three_setting_families():
    design = bayer_sensitivity_design()
    counts = design.groupby("experiment").size().to_dict()
    assert counts == {
        "common_translation": 64,
        "relative_vegetation_phase": 64,
        "subcell_resolution": 4,
    }

    common = design[design["experiment"] == "common_translation"]
    relative_y = (
        common["vegetation_phase_y"] - common["building_phase_y"]
    ) % 8
    relative_x = (
        common["vegetation_phase_x"] - common["building_phase_x"]
    ) % 8
    assert np.all(relative_y == 3)
    assert np.all(relative_x == 5)

    relative = design[
        design["experiment"] == "relative_vegetation_phase"
    ]
    assert relative["building_phase_y"].nunique() == 1
    assert relative["building_phase_x"].nunique() == 1
    assert len(
        relative[
            ["vegetation_phase_y", "vegetation_phase_x"]
        ].drop_duplicates()
    ) == 64


def test_bayer_multiscale_design_preserves_500m_extent():
    design = bayer_multiscale_design()
    assert design["nominal_resolution_m"].tolist() == [
        1.0,
        5.0,
        10.0,
        30.0,
    ]
    assert design["subcells_per_coarse"].tolist() == [500, 100, 50, 17]
    reconstructed = (
        design["effective_resolution_m"]
        * design["subcells_per_coarse"]
    )
    assert np.allclose(reconstructed, 500.0)
    five = design.iloc[1]
    assert np.isclose(five["effective_resolution_m"], 5.0)
    thirty = design.iloc[3]
    assert np.isclose(thirty["effective_resolution_m"], 500.0 / 17.0)


def test_total_dose_equivalence_uses_symmetric_margin():
    equivalent = _equivalence_test(
        np.array([-0.002, 0.001, 0.003, -0.001]),
        0.02,
    )
    assert equivalent["equivalent_at_0_05"]
    assert equivalent["ci90_low"] > -0.02
    assert equivalent["ci90_high"] < 0.02

    inaccurate = _equivalence_test(
        np.array([0.025, 0.030, 0.028, 0.032]),
        0.02,
    )
    assert not inaccurate["equivalent_at_0_05"]


def test_absolute_accuracy_does_not_cancel_opposite_errors():
    result = _below_margin_test(
        np.array([-0.03, 0.03, -0.03, 0.03]),
        0.02,
    )
    assert not result["accurate_at_0_05"]
    assert np.isclose(result["mean_absolute_error"], 0.03)


def test_directional_anisotropy_is_zero_for_exact_reconstruction():
    azimuth = np.arange(0.0, 360.0, 5.0)
    reference = 0.4 + 0.1 * np.cos(np.deg2rad(4.0 * azimuth))
    result = _directional_anisotropy_metrics(
        azimuth,
        reference,
        reference.copy(),
    )
    assert np.isclose(result["delta_ar"], 0.0)
    assert np.isclose(result["delta_ad"], 0.0)
    assert np.isclose(result["direction_rmse"], 0.0)
