# Financial News and Trade Timing with FinBERT

**Kaung Thant** · Python · Financial text analysis · Event backtesting

When a signal uses every eligible headline from one day, the earliest defensible entry comes after the signal is complete. This ViTrox case study compares three exit rules while enforcing that timing constraint.

**Example data.** The chart uses 178 fictional headline records scored by FinBERT and a synthetic price path. It illustrates the mechanics of the test. The historical ViTrox price and news feeds are excluded.

![Simulated net returns for three exit rules at six calendar horizons](results/exits.png)

[Open the worked notebook](walkthrough.ipynb) · [Read the implementation](backtest.py) · [Inspect the tests](test_analysis.py)

## What changed in the backtest

The original same-day design could enter before the news arrived. The revised design freezes the daily score after 17:00 Malaysian time. A positive score on an observed trading day permits entry at the first observed quote of the next session. The [test suite](test_analysis.py) checks every simulated entry against the final headline time.

1. Keep eligible headlines from 09:00 through 17:00 MYT. Drop exact duplicate timestamp–text pairs, short strings and low-text records. Average **P(positive) − P(negative)** by day.
2. Estimate volatility from up to 20 prior close-to-close returns through the signal date, requiring at least ten. Missing minute closes never become trade prices.
3. Compare exits after 1, 2, 3, 5, 7 and 10 calendar days, using the first observed bar at or after the deadline. Each strategy and horizon can hold one position at a time. The last incomplete observations are excluded for all rules.
4. Subtract a fixed 0.46% round-trip cost. A reversal exits at the first observed close back at or below cost recovery after the rule arms. The alternative sets a target one standard deviation above entry and a stop two below. A gap can cross a threshold.

[Full example table](results/summary.csv) · [Trade audit](results/trades.csv)

For the one-day limit, the timed exit has 27 completed examples. The target and stop rule has 29. A faster exit frees capital for later events, so the comparison includes differences in trade selection. The model classifies text tone. The demonstration assumes fills at observed closes and omits liquidity, latency and market impact.

## Optional model and local inputs

The [example CSV](data/example_scores.csv) includes the fictional text, local timestamps and cached scores. To reproduce inference, activate the environment described below and run:

~~~bash
python -m pip install -r requirements-nlp.txt
python backtest.py --rescore
~~~

The first scoring run downloads [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert/tree/0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031). The checkpoint revision is fixed in the script. Text scoring runs locally. Only use news and price sources you are authorised to analyse.

~~~bash
python backtest.py --workbook "../inputs/RBA Dataset.xlsx"
python backtest.py --workbook "../inputs/RBA Dataset.xlsx" --news "../inputs/US stocks headlines.csv"
~~~

The first command checks the workbook and reports daily risk. The second adds the historical news replay and requires the optional model packages. The paths are examples.

| Input | Required fields |
|---|---|
| Vitrox 1min (Cleaned) | Exchange Time as a complete MYT timestamp, Close |
| Vitrox vs KLCI daily (Cleaned) | Exchange Date, VTRX Close, VTRX Volume, KLCI Close |
| News CSV | date in D/M/YYYY, time in H:MM:SS MYT, headline_raw |

This portfolio edition consolidates two coursework drafts and acknowledges the course’s initial FinBERT exercise. The timing, volatility estimates, exit pricing and trade-count rules have been revised. Historical performance estimates from the earlier design are excluded.

## Run the example

Use Python 3.12 in the repository folder. The example works offline after installation.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python backtest.py
python -m unittest -v
~~~

In Windows PowerShell, create the environment with `py -3.12 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1`. The notebook is optional. To run it, install JupyterLab in the same environment with `python -m pip install jupyterlab`, then use `python -m jupyter lab walkthrough.ipynb`.

The [results](results/) folder contains a snapshot of the example. New runs write to the ignored `local/` folder. Keep private inputs and any notebook outputs containing them off GitHub.
