> The optimal completion strategy (OCS) of Hathaway and Bezdek treats every missing value x_kj as a variable of the c-means functional and sets it to the membership-weighted mean of the prototype coordinates, x_kj=Σ_iμ_ik^m…

Source: https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/08_data_realities/plot_02_ocs_imputation.html

# Imputation by clustering: accuracy of the completed values

The optimal completion strategy (OCS) of Hathaway and Bezdek treats every missing value $x_{kj}$ as a variable of the c-means functional and sets it to the membership-weighted mean of the prototype coordinates, $x_{kj}=\sum_i\mu_{ik}^m v_{ij}/\sum_i\mu_{ik}^m$. Clustering thus delivers an imputation of the data as a by-product. The same formula can be applied *after* a partial-distance (PDS) fit, with memberships that were computed from the observed features only, and the nearest-prototype strategy (NPS) copies the coordinate of the nearest prototype. This example measures how close the completed values come to the truth. Four Gaussian clusters in four dimensions are used because a cluster is then identified by some features better than by others: a sample that lost exactly its discriminating features is ambiguous, and how a strategy treats such samples decides its imputation error. Two baselines put the numbers in perspective: the column mean (what a clustering-free imputer would do) and the *oracle*, the mean of the sample’s true cluster, which is the best any prototype-based imputation can achieve.

```Python
import matplotlib.pyplot as plt
import numpy as np

from fuzzyclust.datasets import [make_fuzzy_blobs](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.datasets.make_fuzzy_blobs.html#fuzzyclust.datasets.make_fuzzy_blobs)
from fuzzyclust.incomplete import [IncompleteFCM](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.IncompleteFCM.html#fuzzyclust.incomplete.IncompleteFCM), [make_mcar](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.make_mcar.html#fuzzyclust.incomplete.make_mcar), [plot_imputation](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.plot_imputation.html#fuzzyclust.incomplete.plot_imputation)
from fuzzyclust.plotting import [PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)

X, y = [make_fuzzy_blobs](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.datasets.make_fuzzy_blobs.html#fuzzyclust.datasets.make_fuzzy_blobs)(n_clusters=4, n_samples_per_cluster=150, n_features=4, random_state=0)
true_means = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([X[y == i].mean(axis=0) for i in range(4)])

def rmse(X_completed, mask):
    """Root mean squared error of the imputed entries."""
    return float([np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html#numpy.sqrt)([np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)((X_completed[mask] - X[mask]) ** 2)))

def baselines(Xm, mask):
    """Column-mean imputation and the oracle (mean of the true cluster)."""
    col_mean = [np.where](https://numpy.org/doc/stable/reference/generated/numpy.where.html#numpy.where)(mask, [np.nanmean](https://numpy.org/doc/stable/reference/generated/numpy.nanmean.html#numpy.nanmean)(Xm, axis=0), Xm)
    oracle = [np.where](https://numpy.org/doc/stable/reference/generated/numpy.where.html#numpy.where)(mask, true_means[y], Xm)
    return rmse(col_mean, mask), rmse(oracle, mask)

```

## Imputing 20 % missing values

The completed matrix is the attribute `X_completed_`. For OCS and NPS it holds the values the algorithm optimized; for PDS it is the post-hoc estimate from the final partition. OCS is run twice: once from a random start and once from the prototypes of the PDS fit, as the `IncompleteFCM` documentation recommends. The scatter plots compare imputed with true values, one color per feature: points on the diagonal are perfect, horizontal bands are samples imputed with the coordinate of a wrong prototype.

```Python
# [snippet:impute]
Xm, mask = [make_mcar](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.make_mcar.html#fuzzyclust.incomplete.make_mcar)(X, missing_rate=0.2, random_state=0, return_mask=True)
pds = [IncompleteFCM](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.IncompleteFCM.html#fuzzyclust.incomplete.IncompleteFCM)(n_clusters=4, strategy="pds", random_state=0).fit(Xm)
models = {
    "PDS (post hoc)": pds,
    "NPS": [IncompleteFCM](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.IncompleteFCM.html#fuzzyclust.incomplete.IncompleteFCM)(n_clusters=4, strategy="nps", random_state=0).fit(Xm),
    "OCS, random start": [IncompleteFCM](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.IncompleteFCM.html#fuzzyclust.incomplete.IncompleteFCM)(n_clusters=4, strategy="ocs", random_state=0).fit(Xm),
    "OCS, PDS start": [IncompleteFCM](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.IncompleteFCM.html#fuzzyclust.incomplete.IncompleteFCM)(n_clusters=4, strategy="ocs", init=pds.cluster_centers_).fit(Xm),
}
errors = {name: rmse(model.X_completed_, mask) for name, model in models.items()}
# [/snippet:impute]
mean_err, oracle_err = baselines(Xm, mask)
print({name: round(e, 3) for name, e in errors.items()}, "column mean:", round(mean_err, 3),
      "oracle:", round(oracle_err, 3))

fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(2, 2, figsize=(10, 9), sharex=True, sharey=True)
for ax, (name, model) in zip(axes.ravel(), models.items(), strict=True):
    [plot_imputation](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.plot_imputation.html#fuzzyclust.incomplete.plot_imputation)(X, model.X_completed_, mask, ax=ax)
    ax.set_title(f"{name}: RMSE {errors[name]:.2f}")
fig.suptitle(f"20 % missing; oracle RMSE {oracle_err:.2f}, column mean {mean_err:.2f}", fontsize=11)
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

![20 % missing; oracle RMSE 0.64, column mean 2.56, PDS (post hoc): RMSE 0.81, NPS: RMSE 0.83, OCS, random start: RMSE 1.29, OCS, PDS start: RMSE 0.90](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_02_ocs_imputation_001.png)

```
{'PDS (post hoc)': 0.812, 'NPS': 0.832, 'OCS, random start': 1.294, 'OCS, PDS start': 0.896} column mean: 2.56 oracle: 0.641

```

## Why OCS can be trapped

OCS and the post-hoc PDS imputation use the same formula; they differ in the memberships. PDS computes them from the observed features only, so a sample whose observed features do not tell two clusters apart keeps an ambiguous membership. In OCS the imputed values take part in the distances: once a missing value leans toward one prototype, the sample looks closer to it, its membership rises, and the next imputation leans further, so the completion confirms itself, right or wrong. From a random start, where the first prototypes are poor, many samples are captured this way. The left panel compares the memberships of the incomplete samples in the randomly started OCS with those of PDS: OCS is far more confident. The right panel shows the imputation error against the PDS membership: the large OCS errors sit on samples that PDS considers ambiguous, and they disappear when OCS starts from the PDS prototypes.

```Python
incomplete = mask.any(axis=1)
ocs, warm = models["OCS, random start"], models["OCS, PDS start"]
conf_pds = pds.membership_[incomplete].max(axis=1)
conf_ocs = ocs.membership_[incomplete].max(axis=1)
max_err = {name: np.abs(model.X_completed_ - X)[incomplete].max(axis=1) for name, model in models.items()}

fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 2, figsize=(11, 4.2))
axes[0].scatter(conf_pds, conf_ocs, s=14, color=[PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[1], alpha=0.7)
axes[0].plot([0.25, 1], [0.25, 1], color="0.3", ls="--", lw=1)
axes[0].set_xlabel(r"PDS: $\max_i \mu_{ik}$")
axes[0].set_ylabel(r"OCS, random start: $\max_i \mu_{ik}$")
axes[0].set_title("Membership of the incomplete samples")
for name, col in (("OCS, random start", [PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[1]), ("OCS, PDS start", [PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[3]), ("PDS (post hoc)", [PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[0])):
    axes[1].scatter(conf_pds, max_err[name], s=12, color=col, alpha=0.7, label=name)
axes[1].set_xlabel(r"PDS: $\max_i \mu_{ik}$ (low = ambiguous sample)")
axes[1].set_ylabel("largest absolute imputation error")
axes[1].set_title("Imputation error against ambiguity")
axes[1].legend(frameon=False, fontsize=8)
for ax in axes:
    ax.grid(True, color="0.9")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

![Membership of the incomplete samples, Imputation error against ambiguity](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_02_ocs_imputation_002.png)

## Parameter study: missing rate and fuzziness exponent

Left: the imputation error against the missing rate, averaged over five random patterns of missing values. The column mean ignores the clusters and is far off at every rate; the oracle is flat because a cluster mean does not depend on how many values are missing. The clustering-based imputations lie in between and degrade as more samples become ambiguous; the randomly started OCS is clearly the worst of them, and the warm-started OCS is close to PDS. Right: the exponent $m$ at 30 % missing. A small $m$ makes the memberships nearly crisp, so ambiguous samples are imputed with the coordinates of one prototype, right or wrong; a large $m$ pulls all imputations toward the grand mean. For PDS the two effects balance in a shallow minimum near $m=2$; the randomly started OCS gains steadily with $m$, because softer memberships weaken the self-confirmation.

```Python
# [snippet:scan]
rates = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
seeds = range(5)
names = ("PDS (post hoc)", "NPS", "OCS, random start", "OCS, PDS start", "column mean", "oracle")

def impute_all(Xr, mr, m=2.0):
    """Imputation errors of the four clustering-based variants."""
    pds = [IncompleteFCM](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.IncompleteFCM.html#fuzzyclust.incomplete.IncompleteFCM)(n_clusters=4, m=m, strategy="pds", random_state=0).fit(Xr)
    fits = {
        "PDS (post hoc)": pds,
        "NPS": [IncompleteFCM](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.IncompleteFCM.html#fuzzyclust.incomplete.IncompleteFCM)(n_clusters=4, m=m, strategy="nps", random_state=0).fit(Xr),
        "OCS, random start": [IncompleteFCM](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.IncompleteFCM.html#fuzzyclust.incomplete.IncompleteFCM)(n_clusters=4, m=m, strategy="ocs", random_state=0).fit(Xr),
        "OCS, PDS start": [IncompleteFCM](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.IncompleteFCM.html#fuzzyclust.incomplete.IncompleteFCM)(n_clusters=4, m=m, strategy="ocs", init=pds.cluster_centers_).fit(Xr),
    }
    return {name: rmse(model.X_completed_, mr) for name, model in fits.items()}

scan = {name: [np.zeros](https://numpy.org/doc/stable/reference/generated/numpy.zeros.html#numpy.zeros)((len(rates), len(seeds))) for name in names}
for a, rate in enumerate(rates):
    for b, seed in enumerate(seeds):
        Xr, mr = [make_mcar](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.make_mcar.html#fuzzyclust.incomplete.make_mcar)(X, missing_rate=rate, random_state=seed, return_mask=True)
        for name, err in impute_all(Xr, mr).items():
            scan[name][a, b] = err
        scan["column mean"][a, b], scan["oracle"][a, b] = baselines(Xr, mr)
# [/snippet:scan]

exponents = (1.1, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0)
m_scan = {name: [np.zeros](https://numpy.org/doc/stable/reference/generated/numpy.zeros.html#numpy.zeros)((len(exponents), len(seeds))) for name in names[:4]}
for a, m in enumerate(exponents):
    for b, seed in enumerate(seeds):
        Xr, mr = [make_mcar](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.make_mcar.html#fuzzyclust.incomplete.make_mcar)(X, missing_rate=0.3, random_state=seed, return_mask=True)
        for name, err in impute_all(Xr, mr, m=m).items():
            m_scan[name][a, b] = err

fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 2, figsize=(12, 4.4))
styles = {"PDS (post hoc)": ("o-", [PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[0]), "NPS": ("^-", [PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[2]), "OCS, random start": ("s-", [PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[1]),
          "OCS, PDS start": ("D-", [PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[3]), "column mean": ("x--", "0.45"), "oracle": (":", "0.2")}
for name in names:
    fmt, col = styles[name]
    axes[0].plot(rates, scan[name].mean(axis=1), fmt, color=col, label=name)
axes[0].set_xlabel("missing rate")
axes[0].set_title("Imputation error against the missing rate")
axes[0].legend(frameon=False, fontsize=8)
for name in m_scan:
    fmt, col = styles[name]
    axes[1].plot(exponents, m_scan[name].mean(axis=1), fmt, color=col, label=name)
axes[1].axhline(scan["oracle"][rates.index(0.3)].mean(), color="0.2", ls=":", label="oracle")
axes[1].set_xlabel("fuzziness exponent $m$")
axes[1].set_title("Effect of $m$ at 30 % missing")
axes[1].legend(frameon=False, fontsize=8)
for ax in axes:
    ax.set_ylabel("RMSE of the imputed values")
    ax.grid(True, color="0.9")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

print("RMSE at 30 % missing:", {name: round(float(scan[name][rates.index(0.3)].mean()), 3) for name in names})
for name in m_scan:
    print(f"{name:18s} RMSE over m:", m_scan[name].mean(axis=1).round(3))

```

![Imputation error against the missing rate, Effect of $m$ at 30 % missing](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_02_ocs_imputation_003.png)

```
RMSE at 30 % missing: {'PDS (post hoc)': 0.94, 'NPS': 1.026, 'OCS, random start': 1.543, 'OCS, PDS start': 1.029, 'column mean': 2.506, 'oracle': 0.644}
PDS (post hoc)     RMSE over m: [0.989 0.957 0.943 0.94  0.943 0.952 0.96 ]
NPS                RMSE over m: [1.031 1.034 1.032 1.026 1.014 0.995 1.   ]
OCS, random start  RMSE over m: [1.731 1.711 1.671 1.543 1.493 1.476 1.463]
OCS, PDS start     RMSE over m: [1.038 1.014 1.005 1.029 1.04  1.034 1.058]

```

**Take-away.** Clustering is a strong imputer when the data have cluster structure: every strategy beats the column mean by a wide margin, because it fills a hole with the coordinate of the right group. The imputation is only as good as the memberships behind it. OCS lets the imputed values vote on the memberships; from a random start it is trapped by its own early imputations, while started from the PDS prototypes it is nearly as accurate as the post-hoc imputation of a PDS fit, which remains the most accurate and the cheapest. If the completed data are the goal, fit with PDS and read `X_completed_` (or warm-start OCS from the PDS fit), and keep $m$ moderate (about 2).

**Total running time of the script:** (0 minutes 2.178 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
