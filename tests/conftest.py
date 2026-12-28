import numpy as np
import pandas as pd
import pytest

from ftxga2m.accounting.data import DECHOW14, RAW28


def synthetic_panel(n_firms: int = 260, years=range(1996, 2004), seed: int = 0) -> pd.DataFrame:
    """Random firm-year panel in the layout of the AAER benchmark (raw items, Dechow ratios, labels)."""
    rng = np.random.default_rng(seed)
    rows = []
    case = 0
    for f in range(n_firms):
        scale = np.exp(rng.normal(5, 1.5))
        start = rng.integers(0, 3)
        episode = rng.random() < 0.12
        e0 = rng.integers(2, len(years) - 1) if episode else -1
        e1 = e0 + rng.integers(1, 3) if episode else -1
        if episode:
            case += 1
        for k, y in enumerate(list(years)[start:], start=start):
            at = scale * np.exp(rng.normal(0, 0.15))
            r = {c: abs(rng.normal(0.1, 0.05)) * at for c in RAW28}
            r["at"] = at
            r["ib"] = rng.normal(0.04, 0.08) * at
            r["ni"] = r["ib"]
            r["txt"] = max(0.0, 0.3 * r["ib"] + rng.normal(0, 0.01) * at)
            r["re"] = rng.normal(0.2, 0.3) * at
            r["prcc_f"] = abs(rng.normal(20, 8))
            r["csho"] = at / 50
            r.update({c: rng.normal(0, 1) for c in DECHOW14})
            mis = int(episode and e0 <= k <= e1)
            if mis:
                r["rect"] *= 1.8
                r["soft_assets"] += 1.0
                r["txt"] *= 0.5
            r.update(gvkey=1000 + f, fyear=y, misstate=mis, p_aaer=float(case) if mis else np.nan,
                     understate=int(mis and case % 7 == 0))
            rows.append(r)
    return pd.DataFrame(rows).sort_values(["gvkey", "fyear"]).reset_index(drop=True)


@pytest.fixture(scope="session")
def panel_frame():
    return synthetic_panel()


@pytest.fixture(scope="session")
def two_domain_data():
    """Two feature domains with a planted interaction between a1 (domain A) and b1 (domain B)."""
    rng = np.random.default_rng(1)
    n = 6000
    X = pd.DataFrame({**{f"a{i}": rng.normal(size=n) for i in range(5)}, **{f"b{i}": rng.normal(size=n) for i in range(4)}})
    logit = -3.5 + 0.8 * X.a0 + 0.6 * X.b2 + 1.6 * (X.a1 > 0.5) * (X.b1 > 0.5)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    domains = {c: ("A" if c.startswith("a") else "B") for c in X.columns}
    return X, y.values, domains
