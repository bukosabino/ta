"""Check that visual Ichimoku does not use future prices for padding."""

import unittest

import pandas as pd

from ta.trend import IchimokuIndicator


class TestVisualIchimokuPrefix(unittest.TestCase):
    def test_visual_span_prefix_is_invariant(self):
        high = pd.Series([11, 12, 14, 17, 18, 19, 20, 25, 80, 100], dtype=float)
        low = high - 2
        for span in ("ichimoku_a", "ichimoku_b"):
            for fillna in (False, True):
                with self.subTest(span=span, fillna=fillna):
                    def calculate(high, low, visual):
                        indicator = IchimokuIndicator(
                            high, low, window1=2, window2=3, window3=4,
                            visual=visual, fillna=fillna
                        )
                        return getattr(indicator, span)()

                    full = calculate(high, low, True)
                    pd.testing.assert_series_equal(
                        full.iloc[:8], calculate(high.iloc[:8], low.iloc[:8], True)
                    )
                    if fillna:
                        self.assertTrue((full.iloc[:3] == 0).all())
                    else:
                        self.assertTrue(full.iloc[:3].isna().all())
                    unshifted = calculate(high, low, False)
                    known = unshifted.iloc[:-3].notna().to_numpy()
                    self.assertTrue(
                        (full.iloc[3:].to_numpy()[known]
                         == unshifted.iloc[:-3].to_numpy()[known]).all()
                    )
