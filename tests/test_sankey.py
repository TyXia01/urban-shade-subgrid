import numpy as np
import pandas as pd

from urban_shade.sankey import aggregate_period_contributions


def test_period_aggregation_preserves_shapley_closure():
    rows = []
    for azimuth in (90.0, 180.0, 270.0):
        for elevation in (20.0, 35.0, 50.0):
            rows.append(
                {
                    "city": "Example",
                    "azimuth_deg": azimuth,
                    "elevation_deg": elevation,
                    "building_shapley": 0.1,
                    "vegetation_shapley": 0.2,
                    "terrain_shapley": 0.05,
                    "combined_blocked_mean": 0.35,
                }
            )
    periods = aggregate_period_contributions(pd.DataFrame(rows))
    assert periods["period"].tolist() == ["Morning", "Midday", "Evening"]
    closure = (
        periods["building_shapley"]
        + periods["vegetation_shapley"]
        + periods["terrain_shapley"]
    )
    assert np.allclose(closure, periods["combined_blocked_mean"])
