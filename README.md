# Reddit Stock Scanner

Finds **early-stage, fundamentally-supported** stock ideas on Reddit — tickers
that are just starting to get attention and are backed by decent
fundamentals, as opposed to whatever is already trending on the front page.

Reddit engagement gets a ticker *onto* the list. Fundamentals decide how it
*ranks*. Everything in between (momentum, discussion quality, poster
credibility, sentiment, pump-risk) is scored transparently — every number
that feeds the final rank is kept in the output, and every ticker gets a
plain-English explanation of why it scored the way it did.

## How it works

```
collector.py      -> pulls posts/comments/author info from Reddit, caches to SQLite
tickers.py        -> extracts & validates ticker symbols from that text
signals.py        -> scores momentum / discussion quality / poster credibility / sentiment
pump_filter.py    -> flags (never silently drops) signs of manufactured hype
fundamentals.py   -> pulls valuation/debt/cash/dilution data via yfinance, ranks survivors
backtest.py       -> replays the pipeline as of a past date, grades it against real returns
report.py         -> writes the ranked CSV + prints a table + explains each score
```

`main.py` wires it all together. `pipeline.py` holds the shared
extract → score → flag → screen → rank logic so `scan` (live) and `backtest`
(historical) can never drift apart from each other.

## Requirements

- Python 3.11+
- A Reddit account (to create API credentials — free, takes 2 minutes)
- No paid APIs required. yfinance and the NASDAQ Trader symbol lists are free.

## Setup

### 1. Install dependencies

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Get Reddit API credentials

1. Log into Reddit and go to <https://www.reddit.com/prefs/apps>.
2. Click **"create app"** / **"create another app"** at the bottom.
3. Fill in:
   - **name**: anything, e.g. `reddit-stock-scanner`
   - **type**: select **script**
   - **description**: optional
   - **about url**: leave blank
   - **redirect uri**: `http://localhost:8080` (required by the form, unused for script apps)
4. Click **create app**.
5. You'll see two values you need:
   - **client_id**: the string under the app name (looks like `Ab1CdEfGhIjKlM`)
   - **client_secret**: labeled "secret"

### 3. Configure `config.yaml`

Copy the example and fill in your credentials (or edit `config.yaml`
directly — either works, but a personal copy keeps secrets out of version
control):

```bash
cp config.yaml config.local.yaml
```

Edit the `reddit:` block:

```yaml
reddit:
  client_id: "Ab1CdEfGhIjKlM"
  client_secret: "your-secret-here"
  user_agent: "reddit-stock-scanner/0.1 by u/your-reddit-username"
```

No username/password is needed — the scanner only reads public data
(read-only mode), it never posts or votes.

Everything else in `config.yaml` is a tunable knob: which subreddits to
scan, the time window, ticker blocklist, scoring weights, pump-detection
thresholds, fundamentals weighting, and backtest settings. Nothing is
hardcoded in the Python modules — if you want to change behavior, change
the config.

### 4. Run a scan

```bash
python main.py scan --config config.local.yaml
```

This will:
1. Pull recent posts/comments from the configured subreddits (cached to
   `data/cache.sqlite` so re-runs don't re-hit the API for fresh data).
2. Extract and validate ticker mentions.
3. Score momentum, discussion quality, poster credibility, and sentiment.
4. Flag pump-risk patterns.
5. Screen surviving tickers' fundamentals via yfinance.
6. Write `output/rankings.csv` and print a summary table.

Run `python main.py scan --skip-collect` to re-score against already-cached
data without hitting the Reddit API again (useful while tuning
`config.yaml`'s scoring weights).

### 5. Backtest

```bash
python main.py backtest --as-of 2026-05-01 --config config.local.yaml
```

Re-runs the scoring pipeline using only the Reddit data already sitting in
your local cache as of that date (it never calls the live API in backtest
mode), then looks up each qualifying ticker's actual price change 1/4/12
weeks later via yfinance. Reports hit rate and average return by score
decile to `output/backtest_results.csv`, for both the Reddit signal score
and the fundamental score.

**Backtesting only works for dates you've already collected data for** —
there's no way to retroactively pull "what Reddit looked like" on a past
date from the API. Run `scan` on a schedule (e.g. daily/weekly) to build
up history worth backtesting against.

## Output

`output/rankings.csv` columns include: `rank`, `ticker`, `adjusted_score`
(Reddit signal, after pump-risk penalty), `fundamental_score`,
`mentions_total`, `growth_pct`, `momentum_score`, `quality_score`,
`credibility_score`, `sentiment_score`, `pump_flags_str`, key fundamentals
(`market_cap`, `pe_trailing`, `ps_ratio`, `ev_ebitda`, `debt_to_equity`,
`dilution_pct`, `price_52w_position_pct`), `low_confidence`, and `why` — a
plain-English explanation built from the same numbers used to compute the
score.

Everything is also logged to `output/scanner.log` (level configurable via
`output.log_level`) — no black-box scores; every flag, discard, and
fallback is traceable.

## Design notes / known limitations

- **Ticker extraction** validates candidates against a downloaded
  NASDAQ/NYSE/AMEX symbol list, but standalone (non-`$cashtag`) matches
  that are also common English words (`ALL`, `IT`, `ON`, `SO`, `ARE`...)
  are inherently ambiguous. The blocklist in `config.yaml` and a
  minimum-occurrence threshold for standalone-only matches
  (`tickers.standalone_min_occurrences`) reduce false positives, but won't
  eliminate them entirely — extend the blocklist as you observe noise.
- **Sector medians** for the fundamentals valuation comparison are computed
  *within the current run's ticker universe* (there's no bundled external
  sector database). `n_peers_in_run` is always reported so a thin
  comparison is visible rather than hidden.
- **Backtesting uses today's fundamentals**, not a point-in-time snapshot —
  yfinance doesn't expose historical fundamentals affordably. Price
  history, in contrast, is properly point-in-time. Weight backtested
  fundamental-rank correlations with more skepticism than the
  Reddit-signal-score correlations for this reason.
- **Comments** are captured at the top level only (per the original spec);
  "comment thread depth" in the quality score is approximated using each
  post's total comment count (`num_comments`), not full nested-reply depth.
- Small/micro-cap tickers frequently have missing fundamentals (no analyst
  coverage, no EV/EBITDA, etc.). These are flagged (`data_quality_flags`,
  `low_confidence`) rather than crashing the pipeline or being silently
  dropped.

## Project structure

```
config.yaml            # all settings: subreddits, weights, thresholds, credentials
requirements.txt
main.py                # CLI entrypoint (scan / backtest subcommands)
src/
  config.py            # YAML config loader
  logger.py            # logging setup
  db.py                # SQLite cache schema + read/write helpers
  net_utils.py          # exponential-backoff retry decorator
  collector.py          # step 1: Reddit data collection (PRAW)
  tickers.py             # step 2: ticker extraction + validation
  signals.py              # step 3: momentum/quality/credibility/sentiment scoring
  pump_filter.py           # step 4: pump/coordination detection
  fundamentals.py           # step 5: yfinance fundamental screen
  pipeline.py                # shared orchestration used by scan + backtest
  backtest.py                 # step 6: historical scoring vs. actual returns
  report.py                    # step 7: CSV/table/plain-English output
data/                   # SQLite cache + downloaded symbol list (gitignored)
output/                 # rankings.csv, backtest_results.csv, scanner.log (gitignored)
```
