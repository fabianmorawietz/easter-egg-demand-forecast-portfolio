import sys
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models import (
    baseline_quantity_predictions,
    fit_learned_weights,
    predict_learned_weights,
)


def lag_frame(lags: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "eier_lag1": lags[:, 0],
            "eier_lag2": lags[:, 1],
            "eier_lag3": lags[:, 2],
        }
    )


class LearnedWeightTests(unittest.TestCase):
    def test_known_weights_are_recovered(self) -> None:
        generator = np.random.default_rng(7)
        lags = generator.uniform(100, 1000, size=(400, 3))
        training = lag_frame(lags)
        training["eier"] = lags @ np.array([0.7, 0.2, 0.0])

        weights = fit_learned_weights(training)

        np.testing.assert_allclose(weights, [0.7, 0.2, 0.0], atol=0.03)

    def test_short_history_falls_back_to_latest_known_season(self) -> None:
        data = pd.DataFrame(
            {"eier_lag1": [100.0], "eier_lag2": [np.nan], "eier_lag3": [np.nan]}
        )

        prediction = predict_learned_weights(np.array([0.5, 0.3, 0.2]), data)

        # Fehlende ältere Saisons übernehmen den jüngsten bekannten Wert.
        self.assertAlmostEqual(float(prediction[0]), 100.0)


class MarketGrowthTests(unittest.TestCase):
    def test_older_seasons_are_scaled_to_current_market_size(self) -> None:
        data = pd.DataFrame(
            {
                "eier_lag1": [100.0],
                "eier_lag2": [100.0],
                "eier_lag3": [100.0],
                "eier_gewichtet_3": [100.0],
                "gruppe_eier_lag1": [2000.0],
                "gruppe_eier_lag2": [1000.0],
                "gruppe_eier_lag3": [1000.0],
            }
        )

        result = baseline_quantity_predictions(data)

        # Der Kunde blieb gleich, der Markt hat sich verdoppelt: Seine älteren
        # Saisons zählen hochgerechnet doppelt (0,6·100 + 0,3·200 + 0,1·200).
        self.assertAlmostEqual(result["gewichtet_mit_marktwachstum"].iat[0], 140.0)
        self.assertAlmostEqual(result["gewichtete_3"].iat[0], 100.0)


if __name__ == "__main__":
    unittest.main()
