"""One test year of the accounting early-warning task.

Builds the financial and tax views, the cross-view residuals and FTX-GA2M for fiscal year 2003
(training on 1991-2001), then reports the screened financial x tax pairs and the risk decomposition.

    ftxga2m download
    python examples/early_warning_single_year.py
"""
from ftxga2m.accounting import AccountingPanel
from ftxga2m.core import CrossDomainGA2M, pair_warning_value
from ftxga2m.evaluation import TemporalProtocol, year_metrics

YEAR = 2003

panel = AccountingPanel("data/raw", cache_dir="cache")
X, domains = panel.design(YEAR)
train, test, y_train, y_test = TemporalProtocol(gap=2).split(panel.meta, YEAR, "onset_next")
print(f"{X.shape[1]} inputs, {train.sum()} training firm-years ({y_train.sum()} onsets), "
      f"{test.sum()} test firm-years ({y_test.sum()} onsets)")

model = CrossDomainGA2M(n_pairs=10).fit(X[train], y_train, domains)
score = model.predict_proba(X[test])[:, 1]
print({k: round(v, 4) for k, v in year_metrics(y_test, score, share=0.05).items()})

dec = model.explain(X[test])
print("\nscreened financial x tax pairs:")
print(pair_warning_value(dec, y_test).sort_values("auc_combination", ascending=False).round(3).to_string(index=False))

top = score.argsort()[::-1][:5]
print("\nrisk decomposition of the five highest-ranked firm-years (log-odds):")
print(dec.by_domain().iloc[top].round(3).assign(gvkey=panel.meta.gvkey.values[test][top]).to_string())
