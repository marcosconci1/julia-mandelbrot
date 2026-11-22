# Regime indicator: research specification

Design note for the refactor of [julia-mandelbrot](https://github.com/marcosconci1/julia-mandelbrot). The object is a market-state nowcast. It is not an entry, exit, or position-sizing system.

The current version classifies six regimes from trend and volatility, estimates the Hurst exponent of price by rescaled range on a short window, wraps the state in a normalized fuzzy membership, and attaches a left tail. This note separates what the 2021–2026 literature still supports from what enters as a column. The criterion is identification: a column must estimate a defined quantity, using data available at \(t\), and have a use that a paper in that window authorizes.

Papers before 2021 are not in the bibliography. Where a classical result is the antecedent, the evidence used is the recent re-evaluation.

## 1. Question

Given a price series up to \(t\), what summary state is identifiable, and which columns does that state justify?

The useful state is the partition of the \((\mu, \sigma)\) plane into six cells, plus the transition dynamics between cells, plus two quantities that are not direction: the observed roughness of realized log-volatility, and the left tail. The Hurst exponent of signed returns, chart patterns, and fuzzy membership do not enter that state.

## 2. Out of scope

The indicator does not emit an entry, an exit, a size, or a risk limit. Those decisions consume the columns. Also excluded, with the reason in section 4:

- chart-pattern recognition;
- price Hurst as a trend or mean-reversion label;
- fuzzy membership treated as a probability;
- a synthetic series in place of the order book;
- portfolio optimization, QUBO, or annealing;
- discounted cash flow.

## 3. What the 2021–2026 literature fixes

Realized volatility is rough and persistent at the same time. Bennedsen, Lunde, and Pakkanen (2022), in the Journal of Financial Econometrics, separate short-run from long-run behavior in stochastic volatility and estimate realized measures on a wide panel of assets. The series is rough at short scale and very persistent at long scale. Models that use both properties beat a broad set of benchmarks in volatility forecasting. That is the authorized use: volatility forecast, not direction.

Cross-asset measurement confirms the roughness of the realized series and shows that the number is not unique. Mouti (2026), on a common pipeline over 2010–2025, covers 3,926 U.S. equities, 34 CME futures roots, rates, FX, commodities, and options on 44 underlyings. The median Hurst exponent of realized volatility runs from \(0.05\) in livestock, through \(0.07\) to \(0.10\) in rates, FX, agriculture, energy, and metals, to \(0.13\) in single stocks and \(0.20\) in equity indices. Option-implied \(H\) is identified only where the leverage effect produces a clean skew. On indices, implied \(H\) sits at \(0.21\) to \(0.28\), just above realized. In rates and FX the ATM skew regression does not identify \(H\), even though realized volatility remains rough.

Cont and Das (2024), in Sankhya B, cut the interpretation. Even when instantaneous volatility is diffusive, with the same roughness as Brownian motion, realized volatility exhibits an apparent \(H\) well below \(1/2\). The bias comes from the estimation error of the realized measure itself. A low \(H\) on the realized column does not identify fractional latent volatility. The column describes the observed series. It does not prove the latent process.

The tail remains the object of loss risk, and the functional the recent literature forecasts is expected shortfall, not standard deviation. Candia and Herrera (2024), in the Journal of Empirical Finance, review dynamic extreme-value models for VaR, expected shortfall, and expectiles. The dynamics depend on the occurrence and the size of the excess over a high threshold. Out-of-sample comparison, with the model confidence set, is the protocol. Hou, Kong, Wang, and Wu (2026), in a preprint, separate a tail-severity factor from a mean factor and a quantile factor: common loss severity is not redundant with the center of the distribution. A preprint does not enter as evidence of a premium. It enters as a reason to keep CVaR orthogonal to the drift state.

A published rule is not reused as a column. Falck, Rej, and Thesmar (2022), in Quantitative Finance, replicate 60 published strategies. Outside the original sample, the Sharpe ratio is about half the in-sample Sharpe ratio. Decay is larger for more recent papers. Chuang, Chuang, Wang, and Xu (2024), in the Pacific-Basin Finance Journal, test 38,456 technical rules on the SSEC and the GEM, from 2010 to 2021, with a data-snooping control. Few complex rules beat the SSEC in subperiods. None beat the GEM. With transaction costs, what remained in sample turns negative out of sample. A chart pattern is not a state.

A normalized score is not a probability. Arrieta-Ibarra, Gujral, Tannen, Tygert, and Xu (2022), in the Journal of Machine Learning Research, separate a probabilistic prediction from the realized outcome. Calibration is a reliability diagram: realized frequency against predicted probability. A miscalibration metric summarizes the deviation of that diagram. Without that comparison, a membership that sums to 1 remains a score.

## 4. What leaves

| Current component | Reason, with a 2021–2026 paper |
| --- | --- |
| `hurst` by R/S on price, window 100, cut at 0.45 and 0.55 | Direction is not the object in which Bennedsen, Lunde, and Pakkanen (2022) find memory. Memory is in volatility. |
| `hurst_regime` as Trending / Mean-Reverting | \(H\) of the signed return does not pick a side. |
| `rescaled_range` as implemented | It is not an estimator of realized log-volatility roughness. It is not reused. |
| Normalized trapezoidal fuzzy membership, read as a probability | Arrieta-Ibarra et al. (2022): without a reliability diagram there is no probability. |
| Chart patterns | Chuang et al. (2024): after snooping and cost, the out-of-sample result does not pay. Falck, Rej, and Thesmar (2022): published Sharpe halves. |
| Synthetic series in place of the book | No paper in this window identifies queue, cancellation, or spread from a price path. |
| DCF, QUBO, annealing | Not a function of a price series. |

Price Hurst may remain as a diagnostic column, on returns, window of at least 252, with block-bootstrap standard error, and no label. It does not enter the regime rule.

## 5. What stays

1. Dimensionless trend: OLS slope of log price, divided by realized volatility over the same window.
2. Realized volatility and its rolling percentile. The scale is relative to the asset itself.
3. Six cells, as a discretization of \((\mu, \sigma)\), with the trend threshold set by a rolling quantile through \(t-1\). A fixed threshold of 0.2 has no invariant unit.
4. Transition matrix and duration, counted on the past only. The test is log-loss against persistence, not a theorem of six states.
5. Conditional mean return and conditional CVaR given the state, also on the past only.
6. Roughness of realized log-volatility, as a descriptor of the observed series and as an input to volatility forecasting (Bennedsen, Lunde, and Pakkanen, 2022). Not as proof of fractional latent volatility (Cont and Das, 2024). Not as a side.
7. Left tail: CVaR and drawdown, orthogonal to the six cells (Candia and Herrera, 2024).

## 6. Specification

One row per bar, published at \(t\) with information available at \(t\). Nothing on the row uses \(t+1\).

### 6.1 Trend and volatility

Let \(p_t = \log P_t\) and \(r_t = p_t - p_{t-1}\). On the window \([t-n+1, t]\),

\[
\widehat{\beta}_t = \arg\min_\beta \sum_{i=0}^{n-1} \bigl(p_{t-i} - a - \beta (n-1-i)\bigr)^2
\]

\[
\hat\sigma_t = \sqrt{\frac{1}{n-1}\sum_{i=0}^{n-1} r_{t-i}^2}
\]

\[
\text{trend\_strength}_t = \frac{\widehat{\beta}_t}{\hat\sigma_t / \sqrt{n}}
\]

Annualized realized volatility is a separate column. The percentile is the rank of \(\hat\sigma_t\) in the preceding long window.

Research default, to be calibrated: \(n = 63\) sessions for trend and volatility; percentile window of 252. Direction thresholds: the 30 and 70 quantiles of `trend_strength` on the 252 window, computed through \(t-1\). Volatility threshold: percentile 67 through \(t-1\). Cell:

| trend | vol | regime |
| --- | --- | --- |
| above the 70 quantile | below 67 | Bull Quiet |
| above the 70 quantile | above 67 | Bull Volatile |
| between 30 and 70 | below 67 | Sideways Quiet |
| between 30 and 70 | above 67 | Sideways Volatile |
| below the 30 quantile | below 67 | Bear Quiet |
| below the 30 quantile | above 67 | Bear Volatile |

### 6.2 Soft membership

Two logistics, not fuzzy sets.

\[
m^{\text{up}}_t = \Lambda\!\left(\frac{\text{trend\_strength}_t - q_{70,t-1}}{s_{t-1}}\right)
\qquad
m^{\text{down}}_t = \Lambda\!\left(\frac{q_{30,t-1} - \text{trend\_strength}_t}{s_{t-1}}\right)
\]

\[
m^{\text{side}}_t = 1 - m^{\text{up}}_t - m^{\text{down}}_t
\]

with \(\Lambda\) the sigmoid and \(s_{t-1}\) the dispersion of `trend_strength` through \(t-1\). High and low volatility are analogous, around percentile 67. Cell membership is the product. The six-vector sums to 1 by construction. Columns: `membership_1` … `membership_6`.

This is not the probability of the next state. It is a probability only after the reliability diagram in section 7 (Arrieta-Ibarra et al., 2022). Until then, the Shannon entropy of the vector is a low-conviction flag on the score:

\[
H_t = -\sum_{k=1}^{6} m_{k,t}\log m_{k,t}
\]

### 6.3 Transition

Let \(s_t\) be the crisp cell. The count \(N_{ij}\) uses only pairs \((s_u, s_{u+1})\) with \(u+1 \le t-1\).

\[
\hat P_{ij}(t) = \frac{N_{ij}(t)}{\sum_k N_{ik}(t)}
\]

Rolling window of 756 sessions, with a count floor of at least 30 observed transitions out of the current cell. Below the floor, the transition columns are not valid. Columns: `p_next_1` … `p_next_6`, conditional on the current cell. Duration: mean length of past visits to the current cell, `state_duration`.

Conditional mean return and conditional CVaR of the return come from the same window and the same time cut. The conditional CVaR at the 95 quantile needs enough observations per cell to be an estimate: with six cells, a 252 window leaves about 42 observations per cell on average, so the 95 quantile rests on roughly two observations. Two mitigations are permitted, and the choice is declared per run: a longer window for the conditional columns alone (756 sessions, the transition window), or a pooled estimate over neighboring cells with the pooling declared. A cell with fewer than 30 observations in the window marks the conditional columns invalid for that row. A return that uses \(P_{t+h}\) is not written on row \(t\).

### 6.4 Roughness of realized log-volatility

Realized volatility on a short window \(n_v = 20\), then log. The Hurst exponent of that series, by variogram, on a long window \(n_H \ge 252\):

\[
\mathbb{E}\bigl[\bigl(\log\hat\sigma_{t+\tau} - \log\hat\sigma_t\bigr)^2\bigr] \propto \tau^{2H}
\]

The fit uses lags \(\tau = 1, \ldots, 10\) only. Mouti (2026), \S\S 4.4 and 5, shows that fitting beyond short lags is contaminated by mean reversion of the fOU: the local slope slides from \(H \approx 0.19\) at lags \(\le 10\) to \(\approx 0.08\) at long lags on SPY. Longer lags are not used. The regression reports its \(R^2\) next to the estimate.

Column: `hurst_logvol`. Empirical reference for the realized series, not the latent process: class median between \(0.05\) and \(0.20\) (Mouti, 2026). Those medians are computed from intraday realized variance (one-minute TSRV); this library computes realized volatility from daily bars, a coarser object. Averaging smooths the path and smoothness raises \(H\), so the daily-bar column is expected to sit above the cited range. The expected range on daily bars is established on our own data, not imported from Mouti. Use: input to a volatility forecast, together with long-run persistence (Bennedsen, Lunde, and Pakkanen, 2022).

Reading limit, required in the code and in the report: Cont and Das (2024) show that \(H < 1/2\) on the realized series appears even when the instantaneous process is Brownian. The column is not called the Hurst exponent of latent volatility. It does not pick Bull or Bear.

Return Hurst, if retained: window \(\ge 252\), on \(r_t\), with block-bootstrap standard error. No label. The current `rescaled_range` implementation is not reused.

### 6.5 Tail

Loss \(\ell_t = -r_t\). On the 252 window:

- empirical CVaR at the 95 quantile, column `cvar`;
- current drawdown from the window peak, column `drawdown`.

A tail index enters only if the estimator is the peaks-over-threshold estimator used in the comparison of Candia and Herrera (2024), with \(k\) declared and stable out of sample. Without that, Hill on a 252 window is noise and stays out of the contract.

`survival` does not become a seventh cell. It is a side gate: a row can be Bull Quiet and, at the same time, fragile in the tail.

### 6.6 Row contract

| Column | Quantity | Paper |
| --- | --- | --- |
| `regime` | crisp cell of \((\mu,\sigma)\) | discretization; validated by the transition |
| `membership_1..6` | soft score, not a probability | Arrieta-Ibarra et al. (2022) |
| `entropy` | concentration of the score | Arrieta-Ibarra et al. (2022) |
| `p_next_1..6` | causal transition | own test, section 7 |
| `state_duration` | historical duration of the cell | own test, section 7 |
| `cond_mean`, `cond_cvar` | past law of the return given the state | Candia and Herrera (2024), for CVaR |
| `hurst_logvol` | roughness of realized log-volatility | Bennedsen, Lunde, and Pakkanen (2022); Mouti (2026); reading limited by Cont and Das (2024) |
| `cvar`, `drawdown` | observed left tail | Candia and Herrera (2024) |
| `valid` | all windows full and every count floor satisfied (transition count per cell \(\ge 30\)) | — |

`valid` is false while the trend window, the percentile window, the CVaR window, or the transition window is not full.

## 7. Validation

Three tests, before any use as a trading filter.

Calibration. On rows with `valid`, for each \(k \in 1, \ldots, 6\) separately: the frequency of state \(k\) at \(t+1\), grouped by decile of `membership_k`, must rise with the decile. One reliability diagram per membership column. The plot is the reliability diagram of Arrieta-Ibarra et al. (2022). If frequency does not rise, the column remains a score. It is not renamed a probability.

Transition. The matrix \(\hat P(t)\) is compared with the realized frequency at \(t+1\), by log-loss, against two baselines: persistence and the unconditional frequency. If it does not beat persistence out of sample, the matrix does not enter the contract.

Roughness. On a liquid index, `hurst_logvol` must fall materially below \(1/2\). If it returns \(H \approx 1/2\), the estimator is wrong. Passing this test does not authorize the claim that latent volatility is fractional (Cont and Das, 2024). The next use is a forecast of realized volatility, against a baseline that uses persistence only. Without a forecasting gain, the column stays a descriptor and leaves the decision path.

Common protocol: walk-forward. Purge the horizon used in `cond_mean`. Do not shuffle the series. The research metric is log-loss of the next state and the error of realized conditional CVaR. The Sharpe ratio of a rule invented on top of the indicator does not validate the indicator. Falck, Rej, and Thesmar (2022) are the warning: in-sample performance is not the object.

## 8. Refactor map

| Current module | Destination |
| --- | --- |
| `features/trend.py` | Kept. Publishes the version normalized by \(\hat\sigma/\sqrt{n}\). |
| `features/volatility.py` | Keeps realized, ATR, and percentile. Adds the log of short realized volatility for section 6.4. |
| `features/hurst.py` | Stops feeding `regime`. R/S on price leaves. |
| new `features/roughvol.py` | `hurst_logvol` by variogram of realized log-volatility. Docstring cites Cont and Das (2024). |
| `features/tail.py` | Keeps CVaR and drawdown. Hill only if it passes the test in section 6.5. `survival_regime` stops competing with the six cells. |
| `features/fractal.py` | Leaves the indicator path. |
| `regimes/classification.py` | Keeps the six cells. Trend threshold becomes a quantile through \(t-1\). |
| `regimes/fuzzy.py` | Replaced by the logistics in section 6.2. No probability reading before section 7. |
| `analysis/transitions.py` | Promoted to a causal column. Today it is analysis, not a nowcast. |
| `analysis/forward_returns.py` | Remains a research module. Forbidden to write a future return on the state row. |

## 9. References

Window: 2021–2026. Preprints are marked.

Arrieta-Ibarra, I., Gujral, P., Tannen, J., Tygert, M., & Xu, C. (2022). Metrics of calibration for probabilistic predictions. *Journal of Machine Learning Research*, 23(351), 1–54.

Bennedsen, M., Lunde, A., & Pakkanen, M. S. (2022). Decoupling the short- and long-term behavior of stochastic volatility. *Journal of Financial Econometrics*, 20(5), 961–1006.

Candia, C., & Herrera, R. (2024). An empirical review of dynamic extreme value models for forecasting value at risk, expected shortfall and expectile. *Journal of Empirical Finance*, 77, 101488.

Chuang, O.-C., Chuang, H.-C., Wang, Z., & Xu, J. (2024). Profitability of technical trading rules in the Chinese stock market. *Pacific-Basin Finance Journal*, 84, 102278.

Cont, R., & Das, P. (2024). Rough volatility: fact or artefact? *Sankhya B*, 86, 191–223.

Falck, A., Rej, A., & Thesmar, D. (2022). When do systematic strategies decay? *Quantitative Finance*, 22(11), 1955–1969.

Hou, Y., Kong, X., Wang, Y., & Wu, B. (2026). Expected shortfall factor models: common tail losses and expected returns. arXiv:2609.10587. Preprint.

Mouti, S. (2026). Rough volatility across assets. arXiv:2608.16749. Preprint.
