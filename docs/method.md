# Method

## Notation

Firm *i*, fiscal year *t*. `A` is average total assets, `tau_t` the top federal statutory rate (34% through fiscal 1992, 35% afterwards), `PTI = IB + TXT` pre-tax income, `CFO` operating cash flow (ROA minus balance-sheet accruals). The financial view is **F**, the tax view **T**, the cross-view residuals **R**.

## Indicators

### Financial view (28)

| Group | Indicators |
|---|---|
| Dechow et al. (2011) ratios | `dch_wc`, `ch_rsst`, `dch_rec`, `dch_inv`, `soft_assets`, `ch_cs`, `ch_cm`, `ch_roa`, `issue`, `bm`, `dpi`, `reoa`, `EBIT`, `ch_fcf` |
| Profitability and size | `roa`, `size` (log assets), `mve` (log market value), `loss`, `gm` |
| Financing and liquidity | `lev`, `curr`, `int_a`, `sstk_a` |
| Growth and working capital | `sgr`, `rec_s`, `inv_a` |
| Accruals and cash flow | `acc` (balance-sheet accruals, taxes payable kept in operating liabilities), `cfo` |

The 26 non-tax raw items enter the financial domain as well.

### Tax view (13)

| Indicator | Definition |
|---|---|
| `etr` | TXT / PTI for PTI > 0, bounded to [0, 1] |
| `etr_gap` | etr - tau_t |
| `d_etr` | change of etr |
| `tax_a` | TXT / A |
| `d_tax_a` | (TXT_t - TXT_{t-1}) / A |
| `tii_gap` | (PTI - TXT / tau_t) / A, book income not backed by tax-implied income |
| `d_tii_gap` | change of tii_gap |
| `txp_a` | TXP / A |
| `d_txp` | (TXP_t - TXP_{t-1}) / A |
| `txp_txt` | TXP / abs(TXT), bounded to [0, 5] |
| `tax_cash_gap` | TXT / (tau_t A) - CFO / A |
| `sign_incons` | PTI > 0 with TXT <= 0, or PTI < 0 with TXT > 0 |
| `tax_vol` | rolling three-year standard deviation of tax_a |

The raw items TXT and TXP enter the tax domain. All continuous indicators are winsorized at the 1st and 99th percentiles within each fiscal year.

## Cross-view residuals

For a target *m* with input view V_m, an expectation model g_m (LightGBM, Huber loss) is fitted on the training window:

$$
r^{(m)}_{it} = y^{(m)}_{it} - \hat g_m^{(-\kappa(i))}\big(x^{(V_m)}_{it}\big)
$$

Training rows are scored by models that exclude the fold kappa(i) of firm *i* (four folds grouped by firm). Test rows are scored by a model fitted on the whole window. Residuals are standardized within peer groups g (fiscal year x size tercile):

$$
z^{(m)}_{it} = \operatorname{clip}\left(\frac{r^{(m)}_{it} - \operatorname{med}_g r^{(m)}}{1.4826\,\operatorname{MAD}_g r^{(m)}}, -10, 10\right)
$$

| Residual | Target | Inputs |
|---|---|---|
| `r_tax` | tax_a | financial view without EBIT |
| `r_etr` | etr | financial view without EBIT |
| `r_txp` | txp_a | financial view without EBIT |
| `r_dtax` | d_tax_a | financial view without EBIT |
| `r_roa` | roa | tax_a, d_tax_a, txp_a, d_txp, tax_vol, txp_txt, sign_incons, size, lev |
| `r_abs_sum` | sum of the absolute values above | |

The residuals use no labels. In the accounting pipeline they are estimated once per test year and cached.

## Interaction screening

Let Phi_jk(x) be the TreeSHAP interaction value of features j and k under an unconstrained probe (XGBoost, depth 3, 300 rounds). The screening set B contains every training positive and 4,000 random negatives. Each class receives total weight 1/2:

$$
S_{jk} = \sum_{n \in B} w_n \big(|\Phi_{jk}(x_n)| + |\Phi_{kj}(x_n)|\big), \qquad w_n = \frac{1}{2\,|B_{y_n}|}
$$

The K pairs with the largest S_jk are selected among pairs whose members belong to different domains (`mode="cross"`). The other modes (`within`, `any`, `random`) exist for ablations.

## Constrained additive boosting

$$
\operatorname{logit} P(y = 1 \mid x) = \beta_0 + \sum_j f_j(x_j) + \sum_{(j,k) \in P_K} f_{jk}(x_j, x_k)
$$

The model is estimated by XGBoost with depth-two trees and interaction constraints `[[j] for every feature] + [[j, k] for every screened pair]`. A path of a depth-two tree uses at most two features from one admissible set, so every tree is a sum of single-feature and screened-pair functions. Defaults: 500 rounds, learning rate 0.04, subsampling 0.8 for rows and columns, minimum child weight 5, L2 penalty 5, 128 histogram bins, positive-class weight 10, two seeds averaged.

## Decomposition

For an additive model, TreeSHAP interaction values are exact. Phi_jj is the main effect of feature j, 2 Phi_jk is the pure interaction of a screened pair, and Phi_jk = 0 for any other pair:

$$
F(x) = \phi_0 + \sum_{j \in \mathcal{F}} \Phi_{jj}(x) + \sum_{j \in \mathcal{T} \cup \mathcal{R}} \Phi_{jj}(x) + \sum_{(j,k) \in P_K} 2\,\Phi_{jk}(x)
$$

`Decomposition.by_domain()` returns the three sums. For a screened pair, the combination indicator and its synergy are

$$
c_{jk} = \Phi_{jj} + \Phi_{kk} + 2\Phi_{jk}, \qquad \Delta_{jk} = \operatorname{AUC}(c_{jk}) - \operatorname{AUC}(\Phi_{jj} + \Phi_{kk})
$$

and the lift is the positive rate in the top decile of c_jk divided by the base rate.
