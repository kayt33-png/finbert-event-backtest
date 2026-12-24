import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import backtest as b


class TimingTests(unittest.TestCase):
    def test_day_rollover_and_session_filter(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "news.csv"
            path.write_text(
                "date,time,headline_raw\n01/02/2024,24:00:01,Reported profits rose\n02/02/2024,16:59:00,This was before closing\n02/02/2024,17:01:00,This was after closing\n"
            )
            self.assertEqual(
                b.headlines(path).time.tolist(), [pd.Timestamp("2024-02-02 16:59")]
            )

    def test_exits_and_gaps(self):
        path = pd.Series(
            [100, 101, 96, 103],
            index=pd.date_range("2024-01-02 09:00", periods=4, freq="min"),
        )
        for name in ["target_stop", "breakeven"]:
            t, _ = b.exit_bar(path, name, 0.02, b.COST)
            self.assertEqual(path.loc[t], 96)
        self.assertEqual(b.exit_bar(path, "timed", 0.02, b.COST)[0], path.index[-1])

    def test_nonoverlap_and_no_future_news(self):
        news = pd.read_csv(b.ROOT / "data" / "example_scores.csv", parse_dates=["time"])
        prices = b.demo_prices()
        trades, stats = b.experiment(prices, b.daily_signals(news))
        self.assertEqual(len(stats), 18)
        self.assertTrue(
            (trades.entry.dt.normalize() > trades.last_news.dt.normalize()).all()
        )
        self.assertTrue(
            np.allclose(trades.net, trades.exit_price / trades.entry_price - 1 - b.COST)
        )
        for _, g in trades.groupby(["rule", "days"]):
            self.assertTrue((g.entry > g.exit.shift()).iloc[1:].all())

    def test_last_day_untradable(self):
        price = b.demo_prices()
        signals = b.daily_signals(
            pd.DataFrame({"time": [price.index[-1]], "score": [0.8]})
        )
        self.assertTrue(b.simulate(price, signals, "timed", 1).empty)
