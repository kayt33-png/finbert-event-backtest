"""Study exit rules after a complete day of financial news."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
HORIZONS = (1, 2, 3, 5, 7, 10)
COST = 0.0046
MODEL = "ProsusAI/finbert"
REVISION = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"


def demo_prices():
    """Artificial intraday closes on a simplified weekday calendar."""
    rng = np.random.default_rng(714)
    days = pd.bdate_range("2024-01-02", periods=90)
    stamps = [
        day + pd.Timedelta(minutes=m)
        for day in days
        for m in (541, 630, 720, 900, 990, 1020)
    ]
    return pd.Series(
        10 * np.exp(np.cumsum(rng.normal(0, 0.007, len(stamps)))),
        index=pd.DatetimeIndex(stamps, name="time"),
        name="close",
    )


def prices_from_excel(path):
    data = pd.read_excel(
        path, sheet_name="Vitrox 1min (Cleaned)", usecols=["Exchange Time", "Close"]
    )
    # Exchange Time is already a full local timestamp in this export.
    data["Exchange Time"] = pd.to_datetime(data["Exchange Time"], errors="raise")
    data["Close"] = pd.to_numeric(data["Close"], errors="raise")
    series = (
        data.set_index("Exchange Time")["Close"]
        .dropna()
        .sort_index()
        .between_time("09:00", "17:00")
    )
    if (
        series.empty
        or series.index.has_duplicates
        or series.index.hasnans
        or not np.isfinite(series).all()
        or (series <= 0).any()
    ):
        raise ValueError(
            "Expected distinct local timestamps and positive observed prices."
        )
    return series


def market_summary(path):
    """A separate daily check on risk and benchmark alignment."""
    df = (
        pd.read_excel(
            path,
            sheet_name="Vitrox vs KLCI daily (Cleaned)",
            parse_dates=["Exchange Date"],
        )
        .set_index("Exchange Date")
        .sort_index()
    )
    prices = df[["VTRX Close", "KLCI Close"]]
    if (
        prices.index.has_duplicates
        or prices.isna().any().any()
        or (prices <= 0).any().any()
    ):
        raise ValueError("Invalid daily price panel")
    r = prices.pct_change(fill_method=None).dropna()
    x, y = r["KLCI Close"], r["VTRX Close"]
    return pd.Series(
        dict(
            sessions=len(df),
            daily_volatility=y.std(),
            correlation=y.corr(x),
            beta=y.cov(x) / x.var(),
            max_drawdown=(prices.iloc[:, 0] / prices.iloc[:, 0].cummax() - 1).min(),
            mean_volume=df["VTRX Volume"].mean(),
        )
    )


def headlines(path):
    """Parse day-first dates and MYT clock times. 24:xx rolls into the next day."""
    raw = pd.read_csv(path, dtype=str).dropna(subset=["date", "time", "headline_raw"])
    day = pd.to_datetime(raw["date"].str.strip(), format="%d/%m/%Y")
    clock = raw["time"].str.strip()
    if not clock.str.fullmatch(r"(?:[01]?\d|2[0-4]):[0-5]\d:[0-5]\d").all():
        raise ValueError("Expected hour:minute:second in Malaysian time")
    news = pd.DataFrame(
        {"time": day + pd.to_timedelta(clock), "text": raw["headline_raw"].str.strip()}
    )
    good = news.text.apply(
        lambda s: (
            len(s) >= 12 and sum(c.isalpha() or c.isspace() for c in s) / len(s) >= 0.55
        )
    )
    return (
        news.loc[good]
        .drop_duplicates()
        .set_index("time")
        .sort_index()
        .between_time("09:00", "17:00")
        .reset_index()
    )


def score(news):
    """Score text locally. Only load the optional model for unscored text."""
    if news.empty:
        raise ValueError("No eligible headlines.")
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISION
    ).eval()
    labels = {v.lower(): k for k, v in model.config.id2label.items()}
    texts = list(news.text.unique())
    lookup = {}
    with torch.inference_mode():
        for i in range(0, len(texts), 16):
            batch = texts[i : i + 16]
            enc = tokenizer(
                batch, return_tensors="pt", padding=True, truncation=True, max_length=64
            )
            probs = model(**enc).logits.softmax(dim=-1)
            diff = probs[:, labels["positive"]] - probs[:, labels["negative"]]
            lookup.update(zip(batch, diff.tolist()))
    return news.assign(score=news.text.map(lookup))


def daily_signals(news):
    if news.empty or not news.score.between(-1, 1).all():
        raise ValueError("Expected nonempty scores in [-1,1].")
    framed = (
        news.set_index("time").sort_index().between_time("09:00", "17:00").reset_index()
    )
    return framed.groupby(framed.time.dt.normalize()).agg(
        score=("score", "mean"), count=("score", "size"), last_news=("time", "max")
    )


def exit_bar(path, rule, sigma, cost):
    """Fill at the observed close. A gap can produce a loss on an armed exit."""
    growth = path / path.iloc[0] - 1
    if rule == "timed":
        return path.index[-1], "horizon"
    if rule == "breakeven":
        armed = growth.ge(cost).cummax().shift(fill_value=False)
        hit = armed & growth.le(cost)
    elif rule == "target_stop":
        hit = growth.ge(sigma) | growth.le(-2 * sigma)
    else:
        raise ValueError(rule)
    if not hit.any():
        return path.index[-1], "horizon"
    t = hit.idxmax()
    return t, (
        "reversal" if rule == "breakeven" else "target" if growth.loc[t] > 0 else "stop"
    )


def simulate(prices, signals, rule, days, cost=COST):
    """One position at a time within each rule/horizon. All rules require full follow-up."""
    close = prices.groupby(prices.index.normalize()).last()
    sigma = close.pct_change(fill_method=None).rolling(20, min_periods=10).std()
    rows = []
    busy_until = pd.Timestamp.min
    for date, row in signals.iterrows():
        if row.score <= 0 or date not in close.index:
            continue
        # Freeze the daily score at 17:00. Wait until the next observed session.
        i = prices.index.searchsorted(date + pd.Timedelta(days=1))
        if i >= len(prices):
            continue
        entry = prices.index[i]
        if entry <= busy_until:
            continue
        vol = sigma.loc[date]
        if not np.isfinite(vol) or vol <= 0:
            continue
        j = prices.index.searchsorted(entry + pd.Timedelta(days=days))
        if j >= len(prices):
            continue
        end, reason = exit_bar(prices.iloc[i : j + 1], rule, vol, cost)
        assert entry > row.last_news and entry.normalize() > date
        ret = prices.loc[end] / prices.loc[entry] - 1 - cost
        rows.append(
            dict(
                rule=rule,
                days=days,
                signal_date=date,
                score=row.score,
                last_news=row.last_news,
                entry=entry,
                exit=end,
                volatility=vol,
                entry_price=prices.loc[entry],
                exit_price=prices.loc[end],
                reason=reason,
                net=ret,
            )
        )
        busy_until = end
    return pd.DataFrame(
        rows,
        columns="rule days signal_date score last_news entry exit volatility entry_price exit_price reason net".split(),
    )


def experiment(prices, signals):
    groups = []
    summary = []
    for strategy in ("timed", "breakeven", "target_stop"):
        for days in HORIZONS:
            events = simulate(prices, signals, strategy, days)
            if len(events):
                groups.append(events)
            summary.append(
                dict(
                    rule=strategy,
                    days=days,
                    trades=len(events),
                    mean_net_pct=100 * events.net.mean() if len(events) else np.nan,
                    win_pct=100 * events.net.gt(0).mean() if len(events) else np.nan,
                )
            )
    if not groups:
        raise ValueError(
            "No complete positive-signal trades. Check dates, trading hours and the volatility warm-up."
        )
    return pd.concat(groups, ignore_index=True), pd.DataFrame(summary)


def plot(summary, dest, demo):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.8))
    fig.subplots_adjust(left=0.10, right=0.96, bottom=0.19, top=0.73)
    fig.text(
        0.08,
        0.89,
        "How much does the exit rule matter?",
        fontsize=18,
        weight="bold",
        color="#17334c",
    )
    fig.text(
        0.08,
        0.81,
        (
            "SIMULATION   /   Fictional headlines and prices"
            if demo
            else "LOCAL REPLAY   /   Observed prices"
        )
        + "   ·   Mean net return per completed trade",
        fontsize=10,
        color="#496277",
    )
    ax.axhline(0, color="#54697a", lw=1)
    for (rule, g), label, colour, marker in zip(
        summary.groupby("rule", sort=False),
        ["Timed exit", "Breakeven reversal", "Target and stop"],
        ["#325aa1", "#b75625", "#00766f"],
        ["o", "s", "^"],
    ):
        ax.plot(g.days, g.mean_net_pct, marker=marker, color=colour, lw=2, label=label)
    ax.set_xticks(HORIZONS)
    ax.set_xlabel("Holding limit in calendar days", labelpad=9)
    ax.yaxis.set_major_formatter("{x:.1f}%")
    ax.grid(axis="y", color="#d7e2ec", lw=0.6)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors="#425570", pad=6)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    fig.savefig(dest / "exits.png", dpi=170)
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workbook", type=Path)
    cli.add_argument("--news", type=Path)
    cli.add_argument(
        "--rescore",
        action="store_true",
        help="Download FinBERT and score the example text again",
    )
    args = cli.parse_args()
    demo = args.workbook is None
    dest = ROOT / "local" / ("demo" if demo else "replay")
    dest.mkdir(exist_ok=True, parents=True)
    if demo:
        if args.news:
            cli.error("A real news file also needs --workbook.")
        news = pd.read_csv(ROOT / "data" / "example_scores.csv", parse_dates=["time"])
        if args.rescore:
            news = score(news)
        prices = demo_prices()
        print("Simulated prices and fictional headlines")
    else:
        if args.rescore:
            cli.error("--rescore is only for the example.")
        prices = prices_from_excel(args.workbook)
        risk = market_summary(args.workbook)
        print(len(prices), "observed price bars")
        print(risk.to_string())
        risk.to_csv(dest / "market_summary.csv", header=["value"])
        if not args.news:
            return
        news = score(headlines(args.news))
    signals = daily_signals(news)
    trades, summary = experiment(prices, signals)
    signals.to_csv(dest / "signals.csv", index_label="date")
    trades.to_csv(dest / "trades.csv", index=False)
    summary.to_csv(dest / "summary.csv", index=False)
    plot(summary, dest, demo)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
