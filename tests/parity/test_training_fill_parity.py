"""Tier 3: the training fill table reproduces the real parity fixture's inputs.

The fixture's first test window covers 2024-02-26 to 2024-03-26. Training had no
data in 2024, so every input there is training's seasonal fill, which is what
``training_fill.json`` holds. Denormalized, all 2,100 inputs must equal the table.

The committed dummy bundle has random inputs, so this runs only against the real
artifact (``AEROCAST_PARITY_BUNDLE=models``), as the ``parity-real`` CI job does.
"""

from __future__ import annotations

import json
import os
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from aerocast.core.training_fill import FEATURES, load_training_fill

pytestmark = pytest.mark.parity

DUMMY_BUNDLE = Path(__file__).resolve().parents[1] / "fixtures" / "dummy_model"
BUNDLE = Path(os.environ.get("AEROCAST_PARITY_BUNDLE", str(DUMMY_BUNDLE)))
TRAINING_START = date(2019, 1, 1)


@pytest.mark.skipif(
    BUNDLE.resolve() == DUMMY_BUNDLE.resolve(),
    reason="the dummy bundle's fixture inputs are random; the parity-real job runs this",
)
def test_training_fill_matches_parity_fixture_window() -> None:
    info = json.loads((BUNDLE / "dataset_info.json").read_text(encoding="utf-8"))
    scaler = json.loads((BUNDLE / "scaler.json").read_text(encoding="utf-8"))
    with np.load(BUNDLE / "parity_fixture.npz") as archive:
        x = archive["x"][0].astype(np.float64)
        test_index = int(archive["test_index"])
    assert tuple(scaler["features"]) == FEATURES
    fill = load_training_fill()
    assert fill.slots == tuple(info["station_order"])

    # Every window was valid (n_train + n_val + n_test = all windows), so window i starts on day i.
    start = TRAINING_START + timedelta(days=info["n_train"] + info["n_val"] + test_index)
    low = np.array(scaler["feat_min"])
    high = np.array(scaler["feat_max"])
    expected = np.array(
        [
            [
                [fill.value(slot, feature, start + timedelta(days=d)) for feature in FEATURES]
                for slot in fill.slots
            ]
            for d in range(x.shape[0])
        ]
    )

    np.testing.assert_allclose((expected - low) / (high - low), x, rtol=0, atol=1e-6)
