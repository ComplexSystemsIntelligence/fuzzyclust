> A Takagi–Sugeno (TS) fuzzy model consists of c rules whose outputs are combined with the normalized firing strengths β_i(x)=w_i A_i(x)/Σ_j w_j A_j(x).

Source: https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/03_models/plot_01_ts_sinc.html

# Takagi–Sugeno model of a static nonlinearity: clusters become rules

A Takagi–Sugeno (TS) fuzzy model consists of $c$ rules

$$
R_i:\ \text{If } x \text{ is } A_i(x) \text{ then } \hat y_i = a_i x + b_i,\quad [w_i]
$$

whose outputs are combined with the normalized firing strengths $\beta_i(x)=w_i A_i(x)/\sum_j w_j A_j(x)$. Clustering in the product space of inputs and outputs, $\mathbf{z}_k=[x_k\ y_k]^T$, identifies both parts at once: each cluster is a region of the data that is well described by a local linear model, the projection of the cluster onto the input is the antecedent set, and the local model is the consequent. The modified Gath–Geva algorithm of Abonyi, Babuška, and Szeifert fits axis-parallel Gaussian clusters with a local linear model inside, so the antecedents are read off directly and no projection error arises. The classical alternative clusters the product space with Gustafson–Kessel or Gath–Geva and projects the oblique ellipsoids onto the input axes. This example identifies the sinc function both ways and studies the number of rules and the consequent estimator.

```Python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fuzzyclust.models import (
    [TakagiSugeno](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.TakagiSugeno.html#fuzzyclust.models.TakagiSugeno),
    [make_sinc](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.make_sinc.html#fuzzyclust.models.make_sinc),
    [plot_local_models](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.plot_local_models.html#fuzzyclust.models.plot_local_models),
    [plot_membership_functions](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.plot_membership_functions.html#fuzzyclust.models.plot_membership_functions),
)
from fuzzyclust.plotting import [PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)

X, y = [make_sinc](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.make_sinc.html#fuzzyclust.models.make_sinc)(n_samples=300, noise=0.02, random_state=0)
X_test, y_test = [make_sinc](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.make_sinc.html#fuzzyclust.models.make_sinc)(n_samples=1000, noise=0.0, random_state=1)

```

## Four rules from modified Gath–Geva clustering

The engine behind `TakagiSugeno` is [`ModifiedGG`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.ModifiedGG.html#fuzzyclust.models.ModifiedGG). Its clusters consist of Gaussian membership functions on the input, local linear models, and prior probabilities; the rule weights $w_i=\alpha_i/\sqrt{2\pi\sigma_i^2}$ follow from the clustering.

```Python
# [snippet:fit]
ts = [TakagiSugeno](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.TakagiSugeno.html#fuzzyclust.models.TakagiSugeno)(n_clusters=4, random_state=0).fit(X, y)
print(ts.describe(digits=3))
print(f"R^2 on noise-free test data: {ts.score(X_test, y_test):.3f}")
# [/snippet:fit]

fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(2, 1, figsize=(8, 7), gridspec_kw={"height_ratios": [2.4, 1]}, sharex=True)
[plot_local_models](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.plot_local_models.html#fuzzyclust.models.plot_local_models)(ts, X, y, ax=axes[0])
axes[0].set_title("Four local linear models interpolated by the firing strengths")
[plot_membership_functions](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.plot_membership_functions.html#fuzzyclust.models.plot_membership_functions)(ts, X=X, axes=axes[1:])
axes[1].set_title("Gaussian antecedent sets $A_i(x)$ (projection of the clusters)")
axes[1].set_xlabel("x")
axes[0].legend(fontsize=7, frameon=False, loc="upper left")
axes[1].legend(fontsize=7, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.32))
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

![Four local linear models interpolated by the firing strengths, Gaussian antecedent sets $A_i(x)$ (projection of the clusters)](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_01_ts_sinc_001.png)

```
R1: If x1 is N(2.03, 1.26) then y = -0.321*x1 +1.07
R2: If x1 is N(-6.67, 1.88) then y = -0.0487*x1 -0.355
R3: If x1 is N(7.24, 1.78) then y = +0.0418*x1 -0.31
R4: If x1 is N(-1.85, 0.79) then y = +0.387*x1 +1.22
R^2 on noise-free test data: 0.957

```

The local models (colored) are the linear laws of the clusters; the thick parts show where each rule fires ($\beta_i>0.05$). The black curve is the TS output, a smooth interpolation between the local lines; their weights are drawn as shaded areas on the right axis. The antecedent sets below are exactly the Gaussians of the clusters; nothing has been projected or approximated.

## Axis-parallel clusters versus projected ellipsoids

With `antecedent="gk_projected"` or `"gg_projected"` the data are clustered in the $(x, y)$ plane with Gustafson–Kessel or Gath–Geva, and the marginal variance of every cluster along $x$ defines the Gaussian set. The ellipsoids are oblique (they follow the local slope), so the projection loses the information about where exactly the cluster ends along $x$. This is the decomposition error that the modified algorithm avoids.

```Python
variants = {
    "modified GG (axis-parallel)": [TakagiSugeno](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.TakagiSugeno.html#fuzzyclust.models.TakagiSugeno)(n_clusters=4, random_state=0),
    "GG + projection": [TakagiSugeno](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.TakagiSugeno.html#fuzzyclust.models.TakagiSugeno)(n_clusters=4, antecedent="gg_projected", random_state=0),
    "GK + projection": [TakagiSugeno](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.TakagiSugeno.html#fuzzyclust.models.TakagiSugeno)(n_clusters=4, antecedent="gk_projected", random_state=0),
}
fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 3, figsize=(15, 4.4), sharey=True)
grid = [np.linspace](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html#numpy.linspace)(-10, 10, 400)[:, None]
for ax, (name, model) in zip(axes, variants.items(), strict=True):
    model.fit(X, y)
    ax.scatter(X[:, 0], y, s=8, color="0.5", alpha=0.6)
    ax.plot(grid[:, 0], [np.sinc](https://numpy.org/doc/stable/reference/generated/numpy.sinc.html#numpy.sinc)(grid[:, 0] / [np.pi](https://numpy.org/doc/stable/reference/constants.html#numpy.pi)), "k--", lw=1, label="true")
    ax.plot(grid[:, 0], model.predict(grid), color=[PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[0], lw=2, label="TS model")
    for i in range(4):
        ax.axvspan(
            model.centers_[i, 0] - model.sigmas_[i, 0],
            model.centers_[i, 0] + model.sigmas_[i, 0],
            color=[PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[i % len([PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE))],
            alpha=0.12,
            lw=0,
        )
    ax.set_title(f"{name}: $R^2$ = {model.score(X_test, y_test):.3f}")
    ax.set_xlabel("x")
axes[0].set_ylabel("y")
axes[0].legend(fontsize=8, frameon=False)
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

![modified GG (axis-parallel): $R^2$ = 0.957, GG + projection: $R^2$ = 0.858, GK + projection: $R^2$ = 0.945](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_01_ts_sinc_002.png)

The shaded bands are the $\pm\sigma_i$ extents of the antecedent sets. The modified GG model is the most accurate. The projected variants place and size the sets differently because the width of an oblique ellipsoid along $x$ is not the width of its operating region, and the Gath–Geva clusters, whose volumes are free, suffer most from the projection (the central peak is cut off). The paper’s remedy for the projected models is a global re-estimation of the consequents (`consequent="global"`), which compensates for part of the decomposition error at the price of the local interpretation. The next figure shows the product-space view: the GK clusters are ellipses in the $(x, y)$ plane, whereas the modified GG clusters are Gaussians in $x$ with a *line* inside.

```Python
gk_ts = variants["GK + projection"]
fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 2, figsize=(11, 4.4), sharey=True)
from fuzzyclust.plotting import [plot_covariance_ellipses](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_covariance_ellipses.html#fuzzyclust.plotting.plot_covariance_ellipses)  # noqa: E402

axes[0].scatter(X[:, 0], y, s=8, c=[[PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[i % len([PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE))] for i in gk_ts.clusterer_.labels_])
[plot_covariance_ellipses](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_covariance_ellipses.html#fuzzyclust.plotting.plot_covariance_ellipses)(gk_ts.clusterer_.cluster_centers_, gk_ts.clusterer_.covariances_, ax=axes[0])
axes[0].set_title("GK clusters in the product space $(x, y)$")
axes[1].scatter(X[:, 0], y, s=8, c=[[PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[i % len([PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE))] for i in ts.clusterer_.labels_])
local = ts.local_predict(grid)
beta = ts.firing_strengths(grid)
for i in range(4):
    strong = beta[:, i] > 0.05
    axes[1].plot(grid[strong, 0], local[strong, i], color=[PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[i % len([PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE))], lw=2.5)
axes[1].set_title("Modified GG clusters: Gaussian in $x$, linear model in $y$")
for ax in axes:
    ax.set_xlabel("x")
axes[0].set_ylabel("y")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

![GK clusters in the product space $(x, y)$, Modified GG clusters: Gaussian in $x$, linear model in $y$](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_01_ts_sinc_003.png)

## Consequent estimation: local, global, or total least squares

With the antecedents fixed, the consequents can be estimated in three ways. *Local* weighted least squares (one problem per rule, with the memberships as weights) gives local linearizations of the function, which are interpretable but not the best global fit. *Global* least squares estimates all consequents in one problem with the normalized firing strengths as regressors; it gives the smallest prediction error, but the local models lose their meaning where rules overlap. *Total* least squares takes the hyperplane on which the product-space cluster lies (the eigenvector of its smallest eigenvalue).

```Python
rows = 
for consequent in ("local", "global", "tls"):
    model = [TakagiSugeno](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.TakagiSugeno.html#fuzzyclust.models.TakagiSugeno)(n_clusters=4, consequent=consequent, random_state=0).fit(X, y)
    rows.append(
        {
            "consequent": consequent,
            "train RMSE": [np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html#numpy.sqrt)([np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)((model.predict(X) - y) ** 2)),
            "test RMSE": [np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html#numpy.sqrt)([np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)((model.predict(X_test) - y_test) ** 2)),
            "slopes": [np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)(model.coef_[:, 0], 3),
        }
    )
print([pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows).to_string(index=False))

```

```
consequent  train RMSE  test RMSE                         slopes
     local    0.073808   0.073765 [-0.321, -0.049, 0.042, 0.387]
    global    0.067155   0.067715 [-0.355, -0.051, 0.019, 0.274]
       tls    0.073520   0.073611  [-0.324, -0.049, 0.04, 0.388]

```

## Parameter study: the number of rules

More rules give a finer piecewise-linear approximation. Both errors fall with the number of rules, though not monotonically: the five-rule model is worse than the four-rule one, because the clustering, not the prediction error, places the rules. With 300 samples, the error on the noise-free test data keeps falling up to twelve rules (to about 0.016, below the noise level of 0.02), so in this range the rules do not yet fit the noise.

```Python
# [snippet:n_rules]
n_rules = [2, 3, 4, 5, 6, 8, 10, 12]
table = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(
    {
        "rules": n_rules,
        "train RMSE": [
            [np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html#numpy.sqrt)([np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)(([TakagiSugeno](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.TakagiSugeno.html#fuzzyclust.models.TakagiSugeno)(n_clusters=c, random_state=0).fit(X, y).predict(X) - y) ** 2))
            for c in n_rules
        ],
        "test RMSE": [
            [np.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html#numpy.sqrt)([np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)(([TakagiSugeno](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.TakagiSugeno.html#fuzzyclust.models.TakagiSugeno)(n_clusters=c, random_state=0).fit(X, y).predict(X_test) - y_test) ** 2))
            for c in n_rules
        ],
    }
)
# [/snippet:n_rules]
print(table.round(4).to_string(index=False))

fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(6, 4))
ax.plot(table["rules"], table["train RMSE"], "o-", color=[PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[0], label="training data (noisy)")
ax.plot(table["rules"], table["test RMSE"], "s-", color=[PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[1], label="test data (noise-free)")
ax.axhline(0.02, color="0.5", ls=":", label="noise level")
ax.set_xlabel("number of rules $c$")
ax.set_ylabel("RMSE")
ax.set_title("Approximation error versus number of rules")
ax.legend(frameon=False, fontsize=8)
ax.grid(True, color="0.9")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

![Approximation error versus number of rules](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_01_ts_sinc_004.png)

```
rules  train RMSE  test RMSE
    2      0.2343     0.2436
    3      0.1599     0.1629
    4      0.0738     0.0738
    5      0.0958     0.0990
    6      0.0407     0.0383
    8      0.0333     0.0293
   10      0.0288     0.0228
   12      0.0233     0.0162

```

**Take-away.** Product-space clustering turns every cluster into a rule: the cluster’s extent along the inputs is the antecedent, and the linear law hidden in the cluster is the consequent. Modified Gath–Geva clustering fits axis-parallel Gaussians with a local linear model inside, so the rules are exactly the clusters; GK or GG clustering of the product space needs a projection that introduces a decomposition error. Local weighted least squares keeps the consequents interpretable, whereas global least squares minimizes the prediction error. The number of rules is the main complexity parameter: four rules already give $R^2\approx0.96$, six bring the test RMSE below 0.04, and up to twelve rules the model does not overfit these 300 samples.

**Total running time of the script:** (0 minutes 1.856 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
