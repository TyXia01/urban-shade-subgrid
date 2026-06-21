import numpy as np

from urban_shade.occupancy import (
    allocate_fraction,
    coarse_fraction_from_subgrid,
)


def test_balanced_bayer_has_bounded_fraction_error():
    fractions = np.array(
        [[0.0, 0.03, 0.25], [0.51, 0.78, 1.0]], dtype=np.float32
    )
    size = 20
    occupancy = allocate_fraction(fractions, size, method="bayer")
    reconstructed = coarse_fraction_from_subgrid(occupancy, size)
    maximum_quantization_error = 0.5 / (size * size)
    assert np.max(np.abs(reconstructed - fractions)) <= (
        maximum_quantization_error + 1e-7
    )


def test_bayer_is_deterministic_and_phase_sensitive():
    fractions = np.full((1, 1), 0.37, dtype=np.float32)
    first = allocate_fraction(fractions, 20, method="bayer", phase=(0, 0))
    repeated = allocate_fraction(fractions, 20, method="bayer", phase=(0, 0))
    shifted = allocate_fraction(fractions, 20, method="bayer", phase=(1, 2))
    assert np.array_equal(first, repeated)
    assert not np.array_equal(first, shifted)
    assert np.isclose(first.mean(), shifted.mean())


def test_bernoulli_ensemble_converges_to_fraction():
    fractions = np.full((2, 2), 0.3, dtype=np.float32)
    means = []
    for seed in range(100):
        occupancy = allocate_fraction(
            fractions,
            10,
            method="bernoulli",
            rng=np.random.default_rng(seed),
        )
        means.append(float(occupancy.mean()))
    assert abs(np.mean(means) - 0.3) < 0.01

