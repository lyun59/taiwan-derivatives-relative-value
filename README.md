# Taiwan Derivatives Relative Value

[![ci](https://github.com/lyun59/taiwan-derivatives-relative-value/actions/workflows/ci.yml/badge.svg)](https://github.com/lyun59/taiwan-derivatives-relative-value/actions/workflows/ci.yml)

Intraday relative-value research on Taiwan's derivatives market, built end to end on public tick data:

1. **TXO volatility-smile mean reversion.** Fit the TAIEX index-option (TXO) implied-volatility smile every minute, trade the strikes that deviate from it, and delta-hedge with micro futures.
2. **TSMC on three venues.** TAIFEX single-stock futures vs the NYSE ADR minute by minute, and how the ADR's overnight move reaches the Taiwan Stock Exchange (daily, 2010–2026).

The emphasis is on doing the research correctly: implied vols synchronised to the second, fills only at prices that actually traded, exchange fees and taxes, a chronological in-sample / out-of-sample protocol with a multiple-testing correction. It reports what survives, including what doesn't.

> Background: an independent project on public data. It extends a topic I first explored as a quantitative research intern in 2025. See [Background](#background).

<p align="center"><img src="reports/figures/txo_equity_is_oos.png" width="88%"></p>

## Results at a glance

**TXO strategy.** The last 10 of 30 trading days are out-of-sample and were not used for any choice.

| | In-sample (20 days) | Out-of-sample (10 days) |
|---|---:|---:|
| Trades | 61 | 14 |
| Win rate | 54.1% | 50.0% |
| Net P&L (one-lot, NT$) | +19,880 | +560 |
| Sharpe ratio, daily P&L, annualised [95% bootstrap CI] | 3.06 [−4.6, 9.5] | 0.27 [−13.5, 8.9] |
| Max drawdown, minute-level mark-to-market (% of NT$1M) | −2.1% | −1.1% |
| Probabilistic Sharpe, P(true SR > 0) | 0.82 | 0.52 |
| Deflated Sharpe ratio (864 configurations searched) | ≈ 0 | – |
| Sharpe **before** transaction costs | 6.0 | 2.1 |

**Takeaways**

- **TXO smile:** the smile residual is a real, mean-reverting signal. The selected rule is profitable before costs in both samples. After TAIFEX's tick-size spread, the NT$14 fee and the 0.1% tax per side, the out-of-sample result is flat and statistically indistinguishable from zero. The in-sample Sharpe does not survive deflation for the 864 configurations searched.
- **Hedging:** Black-76 delta over-hedges TAIEX calls; the empirical one-minute delta of a 0.30-delta call is 0.23. A Hull–White minimum-variance delta, fitted in-sample, cuts the out-of-sample hedging-error variance of calls by **9.3%** (puts show no bias and no gain).
- **ADR lead-lag:** the ADR's move after the Taipei close explains about half of the variance of TSMC's next opening gap in Taipei (R² 0.45 / 0.50 in / out of sample), but the opening auction passes through only **~45%** of it. The rest drifts in during the day: t = 4.4 in 2010–2021, weaker at t = 1.5 in 2021–2026. It never pays Taiwan's day-trading costs.
- **Intraday futures–ADR spread:** the TAIFEX-futures-vs-ADR spread's gross edge per trade is a fraction of the round-trip cost, and it changes sign out-of-sample.

## Contents

1. [Data](#1-data)
2. [TXO smile mean reversion: method](#2-txo-smile-mean-reversion-method)
3. [TXO results](#3-txo-results)
4. [TSMC on three venues](#4-tsmc-on-three-venues)
5. [Two bugs caught along the way](#5-two-bugs-caught-along-the-way)
6. [Limitations and next steps](#6-limitations-and-next-steps)
7. [Repository layout and reproduction](#7-repository-layout-and-reproduction)

## 1. Data

| Source | Content | Period | Size |
|---|---|---|---|
| TAIFEX daily tick files (public; last 30 trading days) | every trade in TXO options and in TX / MTX / TMF index futures and CDF (TSMC) stock futures; day and night sessions | 2026-11-10 → 2026-12-21 | 20.2 M TXO trades, 151 MB zipped |
| Yahoo Finance, daily | TSM (NYSE ADR), 2330.TW, USD/TWD | 2010-01 → 2026-12 | ~4,000 days each |
| Yahoo Finance, 1-minute | TSM, USD/TWD | 2026-11-23 → 2026-12-21 | 7,593 ADR minutes |

- TAIFEX publishes only the last 30 trading days, which bounds the TXO sample. Raw data is not redistributed: `make data` downloads it.
- A TAIFEX file for trade date *D* holds the night session starting at 15:00 on the previous business day (to 05:00), plus *D*'s day session (08:45–13:45).
- TXO weeklies expire on Wednesdays (`YYYYMMWn`) and Fridays (`YYYYMMFn`); monthlies on the third Wednesday. Expiries are rolled forward over exchange holidays. The calendar is rebuilt from contract codes and checked against the last trade date of all 12 contracts that expired in the sample.
- From the 20.2 M trades: 1.04 M front-expiry option-minutes, of which 704 k out-of-the-money observations within ±6% log-moneyness feed the smile calibration.

## 2. TXO smile mean reversion: method

### 2.1 Implied volatilities synchronised to the second

TXO options are European on the TAIEX. I price them on the *forward* (Black-76), which avoids modelling Taiwan's large, lumpy dividend yield.

- Each minute, a put–call-parity forward $F_K = K + e^{rT}(C_K - P_K)$ is taken from the three strikes with the smallest $|C-P|$. Its basis to the TX futures is smoothed with a causal 30-minute rolling median.
- **Every option trade** is priced against $F_t = \mathrm{TX}_t + \text{basis}$, where $\mathrm{TX}_t$ is the last futures trade at or before that second. It is then inverted to an implied vol (safeguarded Newton; puts via parity). Per option and minute, implied vols are volume-weighted.

Why trade by trade: with minute-average prices, option and forward are averaged over different moments, so a fast index move inside the minute alone creates "mispricings". During development, synchronising cut the share of |z| > 3 signals from 3.5% to 2.1%.

### 2.2 Smile calibration: weighted, robust, causal

At the close of every minute, the smile is fitted on the out-of-the-money observations of the last $w \in \{3, 5, 10\}$ minutes, in log-moneyness $x = \ln(K/F)$ with $|x| \le 6\%$:

$$\sigma_i = a_{m(i)} + b\,x_i + c\,x_i^2 \qquad \text{(quadratic)} \qquad\qquad \sigma_i = a_{m(i)} + b\,x_i + \sum_k g_k\,(x_i - \kappa_k)_+ \qquad \text{(piecewise linear)}$$

- **Per-minute level $a_m$, shared shape.** The ATM vol drifts within minutes; a pooled level would make every strike of the last minute look rich or cheap at once.
- **Liquidity and bid–ask weights:** $w_i = \sqrt{\text{volume}_i}\,/\,(\nu_i^2 + \epsilon^2)$. Here $\nu_i = \tfrac12\,\text{tick}_i / \text{vega}_i$ is the implied-vol uncertainty of half a tick of price (the spread expressed in vol), and $\epsilon$ = 0.5 vol point of model error.
- **Huber IRLS,** so that the mispricings the strategy looks for do not pull the curve towards themselves.
- **Spline guards.** The spline (knots at the 30% / 70% weighted quantiles) requires a minimum knot spacing and three strikes per segment. Any fit whose curve leaves the observed IV range is rejected.

<p align="center"><img src="reports/figures/txo_smile_snapshot.png" width="70%"></p>

### 2.3 Signal

$$z_i = \frac{\sigma_i - \hat\sigma(x_i)}{\sqrt{s^2 + \nu_i^2}}$$

Here $s$ is the robust (MAD) residual scale of the window, so a deviation that the bid–ask spread alone can explain never produces a large z.

<p align="center"><img src="reports/figures/txo_reversion_profile.png" width="95%"></p>

The residual reverts (in-sample data only, chosen signal set):

- **Rich options:** an option with z > 4 is 4.1 vol points rich on average. It loses 1.0 vol point of that within the first minute, before anyone could act on it. What is left after a one-minute delay is 0.35 vol points after 5 minutes and 0.64 after 20.
- **Value:** a near-the-money weekly option is worth about NT$480 per vol point, so the tradable reversion is NT$170–340 per contract.
- **Costs:** a round trip costs NT$100–600 depending on the premium's tick size, plus fees, tax and the hedge. That arithmetic is the whole story of this strategy.

### 2.4 Strategy, execution and risk controls

| Rule | Choice |
|---|---|
| Universe | front-expiry OTM options, \|ln K/F\| ≤ 3%, premium ≥ 5 points, ≥ 2 contracts traded in the signal minute |
| Entry | \|z\| ≥ z<sub>entry</sub> at the close of minute *t*: sell rich / buy cheap (or one side only) |
| Entry fill | first print of that strike in minute *t*+1, worse by 0.5 tick half-spread + 0.5 tick slippage (TAIFEX tick schedule); no print → no trade |
| Exits | z back to ≤ z<sub>exit</sub> · z-stop at 8 · NT$3,000 loss stop on option + hedge, marked to market · time stop · flat 5 minutes before each session close |
| Exit fill | the option's **next print**, never a model price (stale exits are flagged); hedge lifted the next minute |
| Delta hedge | TMF micro futures (NT$10 per point vs NT$50 for TXO): target −round(5Δ) contracts, rebalanced on a one-contract drift |
| Costs | TXO NT$14 per contract per side + 0.1% tax on premium; TMF NT$5 per side + 0.002% tax + 0.5 point slippage |
| Limits | ≤ 5 open positions, ≤ 2 new per minute, 2-minute cooldown per strike, no entries in the first 5 minutes of a session |

### 2.5 Minimum-variance delta (Hull & White, 2017)

$$\Delta_{MV} = \Delta_{BS} + \frac{\mathcal V}{F\sqrt T}\left(a + b\,\Delta + c\,\Delta^2\right)$$

Fitted on 405,646 in-sample one-minute option / forward changes, separately for calls and puts. Equity-index implied vol falls when the index rises, so Black-76 over-hedges calls. Puts are already close to unbiased, because the steep put skew offsets the effect.

<p align="center"><img src="reports/figures/txo_delta_bias.png" width="60%"></p>

### 2.6 Evaluation protocol

- **Split:** 30 trade dates, chronological. In-sample 2026-11-10 → 12-07 (20 days); out-of-sample 12-08 → 12-21 (10 days).
- **Grid:** 6 signal sets (quadratic / piecewise × 3 / 5 / 10-minute windows) × z<sub>entry</sub> ∈ {2.5, 3, 4, 5} × z<sub>exit</sub> ∈ {0, 0.5} × max hold ∈ {5, 10, 20} min × direction ∈ {both, long, short} × minimum edge ∈ {NT$0, NT$500} = **864 configurations**.
- **Selection:** highest in-sample Sharpe (daily P&L, √252) among configurations with ≥ 40 trades, followed by a single out-of-sample run.
- **Statistics:** bootstrap confidence intervals, the Probabilistic Sharpe Ratio, and the Deflated Sharpe Ratio over the 864 trials. All configurations were also run out-of-sample, but only to test whether in-sample rank carries over.
- **Capital:** NT$1,000,000 is used for percentage figures only; Sharpe ratios do not depend on it.

## 3. TXO results

### 3.1 The selected configuration

Quadratic smile, 3-minute window. Sell options with z ≥ 5 whose deviation is worth at least NT$500 (|residual| × vega × 50). Exit at z ≤ 0.5 or after 20 minutes. Minimum-variance hedge.

| NT$ | In-sample | Out-of-sample |
|---|---:|---:|
| Option P&L (after spread and slippage) | +26,600 | +8,700 |
| Hedge P&L (after slippage) | +1,490 | −6,640 |
| Fees and taxes | −8,210 | −1,500 |
| **Net** | **+19,880** | **+560** |
| Exits by reversion / time / loss stop / z-stop / session end | 36 / 12 / 8 / 3 / 2 | 12 / 2 / 0 / 0 / 0 |

- **P&L concentration:** two in-sample days with ATM implied vol of 74–83% (23 and 26 November) produced +NT$24k. They fall in the most violent stretch of the sample: TAIEX futures slid about 20% between 11 and 23 November, then rose 10% on 24 November. Without the three best trades, the in-sample result is negative.
- **Tick-size cliff:** 48% of the trades were in options priced at ≥ 500 points, where the TAIFEX tick jumps from 1 to 5 points (NT$250). A cost-aware filter on the tick regime is the obvious next test. It is *not* applied here, because choosing it now would use the out-of-sample period.

<p align="center">
<img src="reports/figures/txo_grid_sharpes.png" width="49%">
<img src="reports/figures/txo_is_vs_oos.png" width="45%">
</p>

Across the grid, in-sample rank does carry over (Spearman ρ = 0.64 between in- and out-of-sample Sharpe), mostly because rules that trade often pay costs in both periods. Only 7% of all configurations, and 9% of the top in-sample decile, made money out-of-sample.

### 3.2 Costs, execution and hedging (ablations of the selected rule)

<p align="center">
<img src="reports/figures/txo_cost_sensitivity.png" width="49%">
<img src="reports/figures/txo_hedge_ablation.png" width="49%">
</p>

- **Slippage:** with zero extra slippage the rule earns +NT$1.7k out-of-sample; at one tick it breaks even, and at two ticks it loses in both samples. Execution quality decides the outcome.
- **Passive entries:** limit orders, filled only when the market trades *through* them, are adversely selected. In-sample: 17 trades, −NT$28k.
- **Hedging:** positions last minutes, and for such short holds the option's own noise dominates. Hedging reduces the dispersion of per-trade P&L by 10% in-sample and 25% out-of-sample, but it did not raise the Sharpe ratio here: out-of-sample the hedge lost NT$6.6k while the options made NT$8.7k. The minimum-variance delta's advantage shows up where it should, in one-minute hedging errors (§2.5); for 6-minute trades it is second order.

## 4. TSMC on three venues

TSMC trades as 2330 on the TWSE, as CDF stock futures on TAIFEX (2,000 shares, with a night session), and as the TSM ADR on the NYSE (1 ADR = 5 shares). The ADR expressed in TWD per share is $P_{ADR} \cdot \text{USDTWD} / 5$.

### 4.1 The ADR premium, 2010–2026

<p align="center"><img src="reports/figures/xm_adr_premium.png" width="85%"></p>

The premium averages +6.1% (sd 6.0%), ranging from −6% (2013–14) to +29% (2025); it was about 11% in the last 60 days. Its AR(1) half-life is only about 10 trading days, but around a level that itself wanders with foreign demand and Taiwan's capital-flow frictions. It is not a stationary spread to trade on its own.

### 4.2 Overnight lead-lag from New York to Taipei (daily)

Let $p_t = \ln(P_{ADR}\cdot \text{FX}/5) - \ln(\text{Close}_{t-1})$ be the premium observed *before* the Taipei open of day *t* (last NYSE close vs previous Taipei close). Then:

- $m_t = p_t - \overline{p}_{t-20..t-1}$ is the ADR's move since the last Taipei close;
- $\text{gap}_t$ is the Taipei opening gap;
- $u_t = m_t - \text{gap}_t$ is the part of $m_t$ the open has not absorbed;
- $\text{oc}_t$ is the open-to-close return.

<p align="center"><img src="reports/figures/xm_overnight_leadlag.png" width="95%"></p>

| | In-sample 2010-01 → 2021-04 | Out-of-sample 2021-04 → 2026-12 |
|---|---:|---:|
| gap on m: slope (t-stat), R² | 0.46 (29.6), 0.45 | 0.45 (23.7), 0.50 |
| open-to-close on u: slope (t-stat) | 0.081 (4.4) | 0.026 (1.5) |
| "follow the ADR" day trade, Sharpe before costs | 1.50 | 0.54 |
| same, after 0.24% round-trip day-trade costs | −1.99 | −2.82 |

The best in-sample rule (trade only when |u| > 2%) still loses after costs in both samples (Sharpe −0.51 / −1.14).

### 4.3 Intraday: TAIFEX CDF vs the NYSE ADR

The NYSE session (22:30–05:00 Taipei time in winter) falls inside TAIFEX's night session. Over 19 overlapping sessions (7,216 minutes; the CDF front month traded in 65% of them):

- **Spread:** $s_t = \ln \text{CDF}_t - \ln(P_{ADR,t}\,\text{FX}_t / 5)$ averages −617 bp (ADR premium plus futures basis), with one-minute changes of 8.4 bp (sd).
- **Rules tested:** a weighted-moving-average z-score of the spread (window 30 / 60 / 120 minutes), traded both as mean reversion and as momentum, one CDF contract against equal-notional ADRs: 96 configurations, chronological split 13 / 6 sessions.
- **Costs:** CDF trades in 1-TWD ticks (≈ 4.5 bp, verified on the tick data), with a NT$7 fee and 0.002% tax; the ADR leg pays 1 bp half-spread plus US$0.0035 per ADR. A round trip costs about **NT$3,140**, ≈ 7 bp of a NT$4.4 M notional.
- **Result:** median gross P&L per mean-reversion trade is +NT$1,222 in-sample and **−NT$355 out-of-sample**. Momentum is the mirror image. No configuration is profitable after costs in both samples.

<p align="center"><img src="reports/figures/xm_intraday_session.png" width="90%"></p>

## 5. Two bugs caught along the way

Two bugs in my own first version of this pipeline were caught by checking outputs against market microstructure, not by looking at the P&L:

- **Model-price exits.** When an option did not trade in the exit minute, the first engine priced the exit from the smile. 81 of 148 exits of the then-best rule were at prices that are not on TAIFEX's tick grid, and they carried more than 100% of its P&L. Exits now wait for the next print (`tests/test_engine.py`).
- **Ill-conditioned splines.** In quiet night-session minutes the spline's two knots could land a few strikes apart, giving hinge slopes of ±50 and a 196% "ATM vol". Knot spacing, segment counts and a range check now guard every fit (`tests/test_smile.py`).

## 6. Limitations and next steps

- **Small sample.** 30 trading days is TAIFEX's public window. Ten out-of-sample days and 14 trades make the confidence intervals wide: this is evidence about signal mechanics and costs, not a track record.
- **Trades, not quotes.** Spreads are assumed from the tick schedule, and fills at the next print ignore queue position and size.
- **Simplified sizing.** One-lot positions, no capacity analysis, no margin model (capital is notional).
- **Unusual regime.** The sample covers an unusual volatility regime: daily ATM implied vol ranged from 35% to 84%.

Next: archive TAIFEX files daily to grow the sample and run walk-forward re-selection; add best-bid/offer data; test the tick-regime filter and skew / term-structure signals; trade the overnight lead-lag through CDF, which costs less than shares.

## 7. Repository layout and reproduction

```
src/twrv/
  data/         TAIFEX tick parser and downloader, Yahoo loaders, TXO expiry calendar
  pricing/      Black-76 and implied vol, PCP / futures-anchored forward, minimum-variance delta
  smile/        tick-synchronous option panels, robust smile models, rolling calibration, diagnostics
  strategies/   TXO event-driven backtester, TSMC cross-listing studies
  backtest/     tick sizes and costs, metrics (Sharpe, PSR, DSR, drawdown), chronological splits
  reporting/    figures
scripts/        pipeline steps: download → bars → signals → backtests → figures
tests/          pytest: pricing, calendar, smile fits, metrics and costs, backtest accounting
reports/        results (JSON / CSV) and the figures in this README
```

```bash
make setup         # virtual environment + package (Python >= 3.11)
make data          # TAIFEX (last 30 trading days) + Yahoo Finance, ~150 MB
make bars signals  # minute bars, option panels, smile calibrations
make txo figures   # grid search, out-of-sample evaluation, ablations, diagnostics
make crossmarket   # TSMC studies
make test lint
```

`make data` fetches whichever 30 days TAIFEX publishes at the time, so a fresh run analyses a different period than the November–December 2026 sample above.

## Background

This project grew out of topics I first worked on as a quantitative research intern in 2025: relative value in TSMC futures and mean reversion in the TXO volatility smile. The code was written for this repository in December 2026 and runs on public data only. No internship data or documents are included, and the project is not affiliated with or endorsed by any former employer. TXO and stock-futures fees follow the [TAIFEX fee schedule](https://www.taifex.com.tw/cht/4/feeSchedules).

## Related work

[SPX Overnight Volatility Arbitrage via SABR Smile Fitting](https://github.com/lyun59/spx-sabr-volatility-arbitrage) asks the same smile-residual question on S&P 500 options, from daily end-of-day data (a course project). There, the data holds each option's last trade of the day. Filling at the very print that produced the signal turns a Sharpe ratio of 1.5 into 19: that is why this repository synchronises implied vols to the second and fills only at later prints.

## References

- F. Black (1976). The pricing of commodity contracts. *Journal of Financial Economics* 3, 167–179.
- J. Hull and A. White (2017). Optimal delta hedging for options. *Journal of Banking & Finance* 82, 180–190.
- D. Bailey and M. López de Prado (2012). The Sharpe ratio efficient frontier. *Journal of Risk* 15(2).
- D. Bailey and M. López de Prado (2014). The deflated Sharpe ratio: correcting for selection bias, backtest overfitting and non-normality. *Journal of Portfolio Management* 40(5).

## License

MIT, see [LICENSE](LICENSE).
