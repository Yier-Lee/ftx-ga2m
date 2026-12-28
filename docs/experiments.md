# Experiments

## Configuration files

A configuration has three parts: paths, tasks and models. `include` merges another file; keys in the including file take precedence.

```yaml
include: [base.yaml]

tasks:
  onset:
    label: onset_next                    # column of panel.meta
    years: {from: 1999, to: 2008}        # or an explicit list
    protocol: {gap: 2}                   # TemporalProtocol arguments: gap, start, window

models:
  ftx_ga2m:
    type: ftx_ga2m
    explain: true                        # store the decomposition for `explain` and `figures`
    tasks: [onset, detect]               # tasks this model runs on
  ftx_ga2m_gap3:
    type: ftx_ga2m
    protocol: {gap: 3}                   # per-model protocol override
    tasks: [onset]
```

`residual_protocol` sets the window of the label-free residual models (default: fiscal years 1991 to t-2).

## Model types

| `type` | Class | Main arguments (defaults) |
|---|---|---|
| `ftx_ga2m` | `FTXGA2MModel` | `blocks` (all five), `n_pairs` (10), `pair_mode` (cross), `seeds` ([0, 1]), `scale_pos_weight` (10), `params`, `residuals` (peer or global), `explain` |
| `xgboost` | `XGBoostModel` | `features` (raw28, dechow or a list of blocks), `seeds`, `scale_pos_weight`, `params` |
| `logistic` | `LogisticModel` | `features`, `C` (0.1); balanced class weights |
| `rusboost` | `RUSBoostModel` | `n_estimators` (300), `learning_rate` (0.1), `min_samples_leaf` (5) |
| `random_forest` | `RandomForestModel` | `features`, `n_estimators` (200), `min_samples_leaf` (10), `max_samples` (0.3) |
| `isolation_forest` | `IsolationForestModel` | `features`, `n_estimators` (300) |
| `trace` | `TRACEModel` | `replicates` ([0, 1]), `params` |
| `agx` | `AGXModel` | `bags` (10), `ratio` (5), `replicates` ([0, 1]), `params` |
| `esge` | `ESGEModel` | `features`, `n_folds` (5) |

Design blocks: `raw_fin` (26 raw financial items), `fin` (28 financial indicators), `raw_tax` (TXT, TXP), `tax` (13 tax indicators), `resid` (6 cross-view residuals).

### Re-implemented detectors

- **TRACE**: four tax-consistency residuals (tax expense, taxes payable and their changes) from cross-fitted LightGBM median and absolute-deviation models fitted within each fiscal year. The conditioning set is 14 non-tax fundamentals, the other tax account and the prior-year target. The residuals are appended to a dollar view and a peer-percentile view of the 28 raw items. Four LightGBM members (15 leaves, 200 rounds, learning rate 0.05, feature fraction 0.7, all positives and 30% of negatives per iteration) are averaged in log-odds. On contemporaneous detection over 2003-2008 this implementation reaches a mean AUC of 0.716, against 0.7157 reported by the original authors.
- **AGX**: 78 features (28 raw items, 14 Dechow ratios, 21 level ratios, 6 Beneish-type indices, 9 double-entry articulation features) in ten accounting concepts. Each tree is restricted to one concept, with 14 monotone constraints. Ten balanced LightGBM bags (all positives, five negatives per positive; 7 leaves, 400 rounds, learning rate 0.03) are averaged in log-odds.
- **ESGE ensemble**: logistic regression, LightGBM and CatBoost with balanced class weights. The weights are proportional to the company-isolated five-fold validation PR-AUC on the training window.

## Adding a model

Any object with a `run(panel, test_year, label, protocol)` method can be registered. The method returns a list of score arrays (one per ensemble member), the test labels and a dictionary of extras:

```python
from ftxga2m.experiments.models import REGISTRY

class MyModel:
    def __init__(self, depth=3):
        self.depth = depth

    def run(self, panel, test_year, label, protocol):
        X, domains = panel.design(test_year)
        train, test, y_train, y_test = protocol.split(panel.meta, test_year, label)
        ...
        return [scores], y_test, {}

REGISTRY["my_model"] = MyModel
```

## Using another data set

The core classes only need a DataFrame, labels and a column-to-domain mapping. For a panel with entity and period columns, combine `CrossViewResidualizer` (entity-grouped cross-fitting and peer standardization), `TemporalProtocol` (rolling split with a gap) and `CrossDomainGA2M`. `AccountingPanel` shows one way to wire them together.

## Runtime

Single core, full panel:

| Step | Time |
|---|---|
| Cross-view residuals, one test year | 20-30 s (cached afterwards) |
| FTX-GA2M, one test year (two seeds) | 10-40 s |
| TRACE residuals, all years | about 4 min (cached) |
| ESGE ensemble, one test year | about 2 min |
| `configs/benchmark.yaml` | about 1.5 h |
| `scripts/reproduce.sh` | about 2.5 h |
