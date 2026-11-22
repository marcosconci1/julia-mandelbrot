# julia-mandelbrot

Market-state regime indicator for daily price series: a nowcast of trend and volatility state, transition dynamics, roughness, and left tail; not an entry/exit system.

## Installation

Requires Python 3.10+ and `uv`.

```bash
git clone https://github.com/marcosconci1/julia-mandelbrot.git
cd julia-mandelbrot
uv sync
```

## Quickstart

Render the one-screen HTML regime report:

```bash
uv run julia-mandelbrot report --source binance --ticker BTCUSDT --start 2024-01-01 --end 2026-11-01 --out report.html
```

Run the section-7 validation suite and print validation verdicts as JSON:

```bash
uv run julia-mandelbrot validate --source binance --ticker BTCUSDT --start 2019-01-01 --end 2026-11-01
```

Use `--source yahoo` for equities and FX tickers (for example, `--source yahoo --ticker SPY`).

## Columns

Default estimation windows, quantiles, and count floors are defined in `IndicatorConfig`:

| Column / Output | Meaning | Estimation Window / Threshold / Floor |
| --- | --- | --- |
| `trend_strength` | OLS slope of log price divided by realized return dispersion \(\hat\sigma / \sqrt{n}\). | 63 sessions (`trend_window=63`). |
| `realized_volatility`, `realized_volatility_percentile` | Sample standard deviation of daily log returns and its trailing percentile rank. | 63-session volatility (`volatility_window=63`); 252-session percentile (`percentile_window=252`). |
| `q30_threshold`, `q70_threshold`, `q67_threshold` | Causal expanding quantile boundaries for trend and volatility classification. | 0.30 and 0.70 trend quantiles; 0.67 volatility quantile, computed through \(t-1\). |
| `trend_state`, `vol_state`, `cell`, `valid` | Partition of \((\mu, \sigma)\) into six regime cells (`low\|low`, `low\|high`, `mid\|low`, `mid\|high`, `high\|low`, `high\|high`, corresponding to Bear/Sideways/Bull \(\times\) Quiet/Volatile) and row validity flag. | Classified against \(t-1\) thresholds (0.30/0.70 trend, 0.67 volatility). `valid` is true only when required windows (63/252/756) are full and count floors (\(\ge 30\)) are met. |
| `trend_m`, `vol_m`, `entropy` | Logistic membership scores around the \(t-1\) thresholds and Shannon entropy of the normalized score pair. These are soft scores, not probabilities. | \(t-1\) quantile thresholds (0.30/0.70 trend, 0.67 volatility); scores clipped to \([10^{-6}, 1 - 10^{-6}]\) before normalization. |
| Transition counts, `p_next_<cell>`, `pooled` | Causal transition counts \((s_u \to s_{u+1})\) and outgoing next-cell probabilities conditioned on the current cell. | 756-session transition window (`transition_window=756`) over \(u+1 \le t-1\); 30-transition floor (`transition_count_floor=30`), pooling all history through \(t-1\) (`pooled=True`) when the window is below 30, or `NaN` if pooled history is also below 30. |
| `state_duration` | Consecutive sessions spent in the active regime cell up to and including \(t\). | Causal run length through \(t\). |
| `cond_mean`, `cond_cvar` | Historical in-cell mean return and left-tail conditional Value-at-Risk for the current cell. | Prior in-cell observations \(u \le t-1\); 30-observation per-cell floor (`transition_count_floor=30`); 0.95 tail quantile (`tail_quantile=0.95`, worst 5%). |
| `realized_log_vol`, `hurst_logvol`, `hurst_r2` | Log of short-window realized volatility, variogram Hurst exponent of observed realized log-volatility, and log-log OLS regression \(R^2\). Describes the observed daily series only, not latent fractional volatility. | 20-session realized volatility (`roughvol_realized_volatility_window=20`); 252-session variogram window (`roughvol_window=252`); fixed lags \(\tau = 1, \ldots, 10\). |
| `cvar`, `drawdown` | Unconditional empirical Expected Shortfall and trailing drawdown from the window peak, orthogonal to the six regime cells. | 252-session window (`tail_window=252`); 0.95 tail quantile (`tail_quantile=0.95`, worst 5% of returns). |

## Guarantees

- Strictly causal: every column at row \(t\) uses observations through \(t\) only, while classification thresholds (`q30_threshold`, `q70_threshold`, `q67_threshold`), transition counts and probabilities (\(u+1 \le t-1\)), and conditional in-cell return statistics (\(u \le t-1\)) are estimated strictly through \(t-1\). No row uses \(t+1\) or sets its own threshold.
- Validation and demotion: `run_validation` (and `julia-mandelbrot validate`) evaluates quantile-binned reliability diagrams, out-of-sample transition log-loss against persistence and unconditional baselines, variogram roughness sanity, and purged walk-forward hit rate. Failed validation demotes a column per the specification: membership outputs remain soft scores rather than probabilities, a transition matrix that does not beat persistence out of sample does not enter the contract, and `hurst_logvol` remains an observed-series descriptor rather than proof of fractional latent volatility.

## Testing

```bash
uv run pytest
```

## Documentation

See [SPECIFICATION.md](SPECIFICATION.md) for the research specification this package implements.
