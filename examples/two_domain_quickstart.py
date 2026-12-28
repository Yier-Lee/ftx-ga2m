"""Cross-domain GA2M on synthetic data with two feature domains.

The outcome depends on main effects in both domains and on one interaction between domain A and domain B.
The screener finds the cross-domain pair, the fitted model keeps every other pair at zero interaction, and the
decomposition separates the contribution of each domain from the interaction.

    python examples/two_domain_quickstart.py
"""
import numpy as np
import pandas as pd

from ftxga2m import CrossDomainGA2M, pair_warning_value
from ftxga2m.evaluation import auc

rng = np.random.default_rng(0)
n = 20000
X = pd.DataFrame({**{f"ledger_{i}": rng.normal(size=n) for i in range(6)},
                  **{f"tax_{i}": rng.normal(size=n) for i in range(4)}})
logit = -4.0 + 0.7 * X.ledger_0 + 0.5 * X.tax_2 + 1.8 * (X.ledger_3 > 0.8) * (X.tax_1 < -0.5)
y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int).values
domains = {c: c.split("_")[0] for c in X.columns}

train = np.arange(n) < 15000
model = CrossDomainGA2M(n_pairs=3, seeds=(0, 1)).fit(X[train], y[train], domains)
print("screened pairs:", model.pairs_)

score = model.predict_proba(X[~train])[:, 1]
print(f"test AUC: {auc(y[~train], score):.3f}")

dec = model.explain(X[~train])
print("\ncontribution by domain (first rows):")
print(dec.by_domain().head().round(3))
print("\nmax |total - log-odds|:", np.abs(dec.total() - model.decision_function(X[~train])).max())
print("\nwarning value of the screened pairs:")
print(pair_warning_value(dec, y[~train]).round(3).to_string(index=False))
