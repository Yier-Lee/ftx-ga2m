# FTX-GA2M

Cross-domain interaction-constrained additive models for explainable financial and tax anomaly detection.

A firm reports its economics twice: once to investors in the financial statements and once, indirectly, through its income tax position. FTX-GA2M models the two views jointly and asks which *combinations* of financial and tax signals precede an accounting misstatement. The fitted model is a generalized additive model with a small set of financial x tax interactions, so every risk score splits exactly into a financial part, a tax part and a cross-domain part.

The core is domain-agnostic and works for any tabular problem whose features fall into two or more domains (ledger vs. tax data, claims vs. provider data, transactions vs. account profiles). The `accounting` package applies it to U.S. 10-K filings labeled with SEC Accounting and Auditing Enforcement Releases (AAERs).

## Features

- **Cross-view residuals.** For each target in one view, a gradient-boosted regressor learns its expected value from the other view. Residuals are cross-fitted with entity-grouped folds and standardized robustly within peer groups.
- **Cross-domain interaction screening.** Candidate pairs that span two domains are ranked by their class-balanced TreeSHAP interaction strength under an unconstrained probe model.
- **Interaction-constrained boosting.** Depth-two trees may split on one feature or on one screened pair. The ensemble is therefore a GA2M, and TreeSHAP interaction values recover its components exactly. The decomposition matches the log-odds to within 1e-5.
- **Warning value of indicator pairs.** Out-of-sample AUC, lift and synergy of every screened combination.
- **Accounting pipeline.** 28 financial and 13 tax indicators from 10-K items, onset and detection labels, and a rolling out-of-time protocol with a label-availability gap.
- **Reference detectors.** Logistic regression, RUSBoost, XGBoost, random forest and Isolation Forest, plus re-implementations of TRACE, AGX and an ESGE-style ensemble, all under the same protocol.
- **Experiment tooling.** YAML configurations, a command-line interface, cached residuals, a paired bootstrap and figures.

## Installation

```bash
git clone <repository-url> ftx-ga2m
cd ftx-ga2m
pip install -e ".[baselines]"      # adds CatBoost for the ESGE ensemble
```

Python 3.10 or newer is required. `requirements-lock.txt` lists the library versions behind the results reported below. With these versions, the scores reproduce bit for bit.

## Quick start

```python
from ftxga2m import CrossDomainGA2M, pair_warning_value

# X: DataFrame, y: 0/1 array, domains: column -> domain label
domains = {c: "ledger" if c.startswith("ledger_") else "tax" for c in X.columns}

model = CrossDomainGA2M(n_pairs=10, seeds=(0, 1)).fit(X_train, y_train, domains)
risk = model.predict_proba(X_test)[:, 1]

dec = model.explain(X_test)          # exact decomposition of the log-odds
dec.by_domain()                      # per-row contribution of each domain and of the interactions
dec.importance()                     # mean |main effect| per feature
pair_warning_value(dec, y_test)      # AUC, lift and synergy of every screened pair
```

`examples/two_domain_quickstart.py` runs this on synthetic data with a planted cross-domain interaction. The screener ranks the planted pair first.

To use the pieces separately:

```python
from ftxga2m import CrossViewResidualizer, ResidualTarget, InteractionScreener

res = CrossViewResidualizer([ResidualTarget("r_tax", target="tax_a", inputs=financial_cols),
                             ResidualTarget("r_roa", target="roa", inputs=tax_cols)])
R = res.fit_transform(df, train_mask, test_mask, groups=firm_id, peer_groups=df[["year", "size_bin"]])

scr = InteractionScreener(n_pairs=10, mode="cross").fit(X_train, y_train, domains)
scr.pairs_, scr.scores_
```

## Accounting early warning

The experiments use the public AAER benchmark of Bao et al. (2020): 146,045 U.S. firm-years (1990-2014) with 28 raw 10-K items and enforcement labels. The data come from the authors' replication repository.

```bash
ftxga2m download                   # writes data/raw/
python examples/early_warning_single_year.py
```

```python
from ftxga2m.accounting import AccountingPanel
from ftxga2m.evaluation import TemporalProtocol
from ftxga2m import CrossDomainGA2M

panel = AccountingPanel("data/raw", cache_dir="cache")
X, domains = panel.design(2003)                  # raw items, financial view, tax view, cross-view residuals
train, test, y_tr, y_te = TemporalProtocol(gap=2).split(panel.meta, 2003, "onset_next")
model = CrossDomainGA2M(n_pairs=10).fit(X[train], y_tr, domains)
```

Labels available in `panel.meta`:

| Label | Definition |
|---|---|
| `misstate` | the firm-year is misstated according to an AAER |
| `onset_next` | clean in year t, misstatement begins in t+1 |
| `onset_over` | `onset_next` restricted to income-increasing cases |
| `onset_2y` | clean in year t, misstated in t+1 or t+2 |

`TemporalProtocol(gap, start, window)` trains on fiscal years `start .. t-gap` (or the last `window` of them) and tests on year t. For the contemporaneous label, training positives from AAER cases that reach into the test year are recoded as in Bao et al. (2020).

## Running experiments

Each configuration file lists tasks and models. Every model runs on its tasks over all test years. Scores are stored as `results/scores/<task>__<model>.pkl`, and existing files are skipped.

```bash
ftxga2m run configs/quick.yaml                    # two test years, about five minutes
ftxga2m run configs/benchmark.yaml                # all models, early warning and detection
ftxga2m run configs/ablation.yaml
ftxga2m run configs/sensitivity.yaml
ftxga2m run configs/robustness.yaml

ftxga2m summarize results/scores --out results/summary.csv
ftxga2m bootstrap results/scores --task onset --reference ftx_ga2m
ftxga2m explain   results/scores --task onset --model ftx_ga2m
ftxga2m figures   results/scores --task onset --models ftx_ga2m agx trace xgb_all
```

`scripts/reproduce.sh` runs everything. On a single core it takes about two and a half hours. See [docs/experiments.md](docs/experiments.md) for the configuration format and the list of model types.

## Results

**Early warning** (`onset_next`): test years 1999-2008, 138 onsets among 51,761 firm-years, two-year label gap. AUC is averaged over test years. AP is computed on within-year percentile ranks pooled over years. Top-k metrics flag the k% highest-ranked firms in each year.

| Model | Mean AUC | AP (%) | NDCG@1% | NDCG@5% | Sens@5% (%) |
|---|---|---|---|---|---|
| Logistic regression, Dechow et al. (2011) ratios | 0.664 | 0.49 | 0.015 | 0.037 | 9.4 |
| Logistic regression, all inputs | 0.656 | 1.39 | 0.043 | 0.065 | 12.3 |
| RUSBoost, 28 raw items (Bao et al., 2020) | 0.607 | 0.42 | 0.004 | 0.031 | 8.7 |
| XGBoost, 28 raw items | 0.658 | 0.55 | 0.017 | 0.046 | 14.5 |
| XGBoost, financial view | 0.664 | 0.66 | 0.021 | 0.062 | 18.1 |
| XGBoost, all inputs | 0.652 | 0.62 | 0.033 | 0.062 | 18.1 |
| TRACE (Chen et al., 2023a) | 0.667 | 0.59 | 0.015 | 0.062 | 17.4 |
| AGX (Chen et al., 2023b) | 0.687 | 1.54 | 0.037 | 0.074 | 15.9 |
| ESGE ensemble (Fan et al., 2026) | 0.659 | 0.51 | 0.012 | 0.043 | 12.3 |
| **FTX-GA2M** | 0.679 | 1.72 | 0.051 | 0.081 | 15.2 |

The paired bootstrap difference in mean AUC is significant at the 5% level against XGBoost on all inputs (+0.027) and RUSBoost (+0.072). The difference to AGX (-0.008, 95% interval [-0.034, 0.019]) is within sampling variability.

**Contemporaneous detection** (`misstate`): test years 2003-2008, protocol of Bao et al. (2020).

| Model | Mean AUC | AP (%) | NDCG@1% | Top-1% hits |
|---|---|---|---|---|
| Logistic regression, Dechow ratios | 0.687 | 1.35 | 0.020 | 5 |
| RUSBoost, 28 raw items | 0.714 | 1.60 | 0.017 | 7 |
| XGBoost, 28 raw items | 0.724 | 1.63 | 0.013 | 5 |
| TRACE | 0.716 | 1.71 | 0.036 | 10 |
| AGX | 0.723 | 1.83 | 0.027 | 8 |
| ESGE ensemble | 0.701 | 1.56 | 0.024 | 7 |
| **FTX-GA2M** | 0.696 | 1.55 | 0.023 | 8 |

**Ablation** on the early-warning task:

| Variant | Mean AUC | AP (%) | NDCG@5% |
|---|---|---|---|
| Full model | 0.679 | 1.72 | 0.081 |
| No interaction terms | 0.675 | 2.15 | 0.083 |
| Random financial x tax pairs | 0.675 | 2.16 | 0.075 |
| Within-domain pairs | 0.670 | 0.86 | 0.070 |
| Unrestricted pairs | 0.674 | 0.86 | 0.074 |
| Without cross-view residuals | 0.679 | 1.67 | 0.075 |
| Financial view only | 0.674 | 0.85 | 0.064 |

Run `ftxga2m explain` to list the financial x tax combinations that FTX-GA2M selects most often. On this benchmark the most persistent ones pair soft assets with the change in tax expense, soft assets with the change in the gap between book income and tax-implied income, and market valuation with the gap between tax-implied income and operating cash flow.

## Method

1. **Indicators.** The financial view holds the Dechow et al. (2011) ratios plus profitability, accruals, cash flow, growth, leverage and liquidity. Accruals keep taxes payable inside operating liabilities, so no financial indicator is built from a tax account. The tax view holds the effective tax rate and its deviation from the statutory rate, tax expense and its change, taxes payable, the gap between book income and tax-implied income, the gap between tax-implied income and operating cash flow, sign conflicts and tax volatility.
2. **Cross-view residuals.** F -> T targets: tax expense, ETR, taxes payable and tax growth, predicted from the financial view. T -> F target: ROA, predicted from pure tax items. Residuals are four-fold cross-fitted by firm and robustly standardized within fiscal-year x size-tercile groups.
3. **Screening.** An unconstrained depth-3 XGBoost probe is fitted on the training window. Interaction values are averaged over all positives and 4,000 negatives with equal class weight. The K strongest financial x tax pairs are kept.
4. **Constrained GA2M.** XGBoost with depth-two trees, interaction constraints {each feature} + {screened pairs}, and two averaged seeds.
5. **Explanation.** TreeSHAP interaction values give the main effect of every feature and the pure interaction of every pair. Domain components, combination indicators and their warning value follow directly.

[docs/method.md](docs/method.md) gives the equations and the full indicator definitions.

## Repository layout

```
configs/                 experiment configurations (YAML)
docs/                    method description and experiment reference
examples/                synthetic and real-data walk-throughs
scripts/reproduce.sh     runs every experiment
src/ftxga2m/
  core/                  residualizer, screener, constrained GA2M, decomposition
  accounting/            data loader, indicators, labels, panel with residual cache
  baselines/             reference detectors, TRACE, AGX, ESGE-style ensemble
  evaluation/            ranking metrics, temporal protocol, paired bootstrap
  experiments/           model registry, runner, result storage, analysis
  plotting/              figures
  cli.py                 command-line interface
tests/                   unit and end-to-end tests on synthetic data
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The suite generates synthetic data and runs in about ten seconds. It checks the metrics against scikit-learn, the protocol masks, recovery of a planted cross-domain pair, exactness of the decomposition, the zero interaction mass outside screened pairs, and an end-to-end run of the experiment runner.

## Data and references

The firm-year data and AAER labels are distributed by Bao et al. at https://github.com/JarFraud/FraudDetection and are not included here. Please follow the terms of that repository.

- Bao, Y., Ke, B., Li, B., Yu, Y. J., & Zhang, J. (2020). Detecting accounting fraud in publicly traded U.S. firms using a machine learning approach. *Journal of Accounting Research*, 58(1), 199-235.
- Chen, J., Zhang, X., & Han, X. (2023a). Explainable identification of tax-related financial reporting anomalies in U.S. public companies: Cross-fitted tax-consistency residuals and Owen-value Shapley propagation. *World Journal of Economics and Business Research*, 1(1), 33-45.
- Chen, J., Han, X., Zhang, X., & Yang, Y. (2023b). Exact concept-level explanations for early detection of financial misstatements. *Eurasia Journal of Science and Technology*, 5(2), 34-48.
- Dechow, P. M., Ge, W., Larson, C. R., & Sloan, R. G. (2011). Predicting material accounting misstatements. *Contemporary Accounting Research*, 28(1), 17-82.
- Fan, H., Liang, Y., Jiao, Y., Ping, W., & Lin, Y. (2026). An explainable temporal machine learning framework for financial fraud risk prediction in listed institutions. *Highlights in Business, Economics and Management*, 70, 173-185.
- Lou, Y., Caruana, R., Gehrke, J., & Hooker, G. (2013). Accurate intelligible models with pairwise interactions. *KDD*, 623-631.
- Lundberg, S. M., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2(1), 56-67.

## License

MIT. See [LICENSE](LICENSE).
