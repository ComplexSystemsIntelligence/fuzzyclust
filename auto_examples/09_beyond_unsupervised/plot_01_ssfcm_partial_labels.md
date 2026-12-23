> Unsupervised clustering finds the structure the distance suggests, which need not be the structure the user means.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_01_ssfcm_partial_labels.html

# Fuzzy c-means with partial supervision: label fraction and weight

Unsupervised clustering finds the structure the *distance* suggests, which need not be the structure the user means. Pedrycz and Waletzky add to the c-means functional a term that penalizes the difference between the memberships of a few *labeled* samples and their labels,

$$
J = \sum_{i,k}\mu_{ik}^2 D_{ik}^2 + \alpha\sum_{i,k}(\mu_{ik}-f_{ik}b_k)^2 D_{ik}^2 ,
$$

where $b_k$ marks the labeled samples and $f_{ik}$ their label memberships. Because the prototypes are shared by labeled and unlabeled samples, a handful of labels can rotate the whole partition. The data set is built for this purpose: two long parallel bars whose natural two-cluster FCM split cuts across both bars, because the variance along the bars dominates the gap between them.

```Python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import [adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)

from fuzzyclust.cluster import [FCM](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.cluster.FCM.html#fuzzyclust.cluster.FCM)
from fuzzyclust.plotting import [PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)
from fuzzyclust.semisupervised import (
    [SemiSupervisedFCM](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.SemiSupervisedFCM.html#fuzzyclust.semisupervised.SemiSupervisedFCM),
    [make_partial_labels](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.make_partial_labels.html#fuzzyclust.semisupervised.make_partial_labels),
    [make_partially_labeled_pair](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.make_partially_labeled_pair.html#fuzzyclust.semisupervised.make_partially_labeled_pair),
    [plot_label_propagation](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.plot_label_propagation.html#fuzzyclust.semisupervised.plot_label_propagation),
)

X, y, y_partial = [make_partially_labeled_pair](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.make_partially_labeled_pair.html#fuzzyclust.semisupervised.make_partially_labeled_pair)(n_samples=300, label_fraction=0.1, random_state=0)

```

## FCM versus partially supervised FCM

Plain FCM splits the bars by a tilted line (ARI around 0.4). With 10 % of the samples labeled (`-1` marks the others, as in scikit-learn’s semi-supervised module) and $\alpha=1$, the prototypes move toward the two bars and the boundary turns toward the gap. The labeled samples are drawn as large black-edged markers; `init="labels"` starts every supervised prototype at the mean of its labeled samples.

```Python
# [snippet:fit]
fcm = [FCM](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.cluster.FCM.html#fuzzyclust.cluster.FCM)(n_clusters=2, random_state=0).fit(X)
ssfcm = [SemiSupervisedFCM](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.SemiSupervisedFCM.html#fuzzyclust.semisupervised.SemiSupervisedFCM)(n_clusters=2, alpha=1.0, random_state=0).fit(X, y_partial)
print(f"FCM ARI = {[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(y, fcm.labels_):.2f}, "
      f"SSFCM ARI = {[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(y, ssfcm.labels_):.2f}, "
      f"accuracy of the class prediction = {ssfcm.score_labels(X, y):.2f}")
# [/snippet:fit]

fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 2, figsize=(11, 4.0), sharex=True, sharey=True)
[plot_label_propagation](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.plot_label_propagation.html#fuzzyclust.semisupervised.plot_label_propagation)(X, [np.full_like](https://numpy.org/doc/stable/reference/generated/numpy.full_like.html#numpy.full_like)(y, -1), labels=fcm.labels_, ax=axes[0], legend=False)
axes[0].scatter(*fcm.cluster_centers_.T, marker="X", s=140, color="black", edgecolor="white", zorder=5)
axes[0].set_title(f"FCM, no labels: ARI = {[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(y, fcm.labels_):.2f}")
[plot_label_propagation](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.plot_label_propagation.html#fuzzyclust.semisupervised.plot_label_propagation)(X, y_partial, ssfcm, ax=axes[1])
axes[1].set_title(f"SSFCM, 10 % labels, $\\alpha=1$: ARI = {[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(y, ssfcm.labels_):.2f}")
for ax in axes:
    ax.set_aspect("equal")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

![FCM, no labels: ARI = 0.39, SSFCM, 10 % labels, $\alpha=1$: ARI = 0.60](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_01_ssfcm_partial_labels_001.png)

```
FCM ARI = 0.39, SSFCM ARI = 0.60, accuracy of the class prediction = 0.87

```

The labeled samples are not clamped: their membership is the convex combination $\frac{1}{1+\alpha}\mu^{\mathrm{FCM}}_{ik}+\frac{\alpha}{1+\alpha}f_{ik}$, so they follow the label to the degree $\alpha/(1+\alpha)$. Plotted against the position *along* the bars, the membership in the upper-bar cluster is clear near the middle of the bars and drifts toward 0.5 at their ends, where both prototypes are almost equally far away: at the ends, spherical prototypes cannot tell the bars apart, and this is where the remaining errors occur. The labeled samples (black) lie closer to their label than their unlabeled neighbors.

```Python
ic = int([np.flatnonzero](https://numpy.org/doc/stable/reference/generated/numpy.flatnonzero.html#numpy.flatnonzero)(ssfcm.label_mapping_ == 1)[0])  # the cluster tied to the upper bar
fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(7.5, 3.4))
for cls in (0, 1):
    mask = (y == cls) & ~ssfcm.labelled_mask_
    ax.scatter(X[mask, 0], ssfcm.membership_[mask, ic], s=10, color=[PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[cls], alpha=0.7,
               label=f"unlabeled, {'upper' if cls else 'lower'} bar")
lab = ssfcm.labelled_mask_
ax.scatter(X[lab, 0], ssfcm.membership_[lab, ic], color="black", s=22, zorder=4, label="labeled samples")
ax.set_xlabel("$x_1$ (along the bars)")
ax.set_ylabel("membership in the upper-bar cluster")
ax.set_title("Memberships along the bars, $\\alpha=1$")
ax.legend(frameon=False, fontsize=8, loc="center right")
ax.grid(True, color="0.9")

```

![Memberships along the bars, $\alpha=1$](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_01_ssfcm_partial_labels_002.png)

## Parameter study: label fraction and weight $\alpha$

For label fractions from 1 % to 30 % and several weights, we record the agreement with the true bars (each label set is drawn once with `random_state=0`). Up to $\alpha=3$ more labels always help. The weight acts non-monotonically: $\alpha=0$ is plain FCM, a moderate weight turns the partition, but a very large one makes the labeled memberships equal to the labels. The supervision term of the labeled samples then vanishes, while that of the unlabeled samples, $\alpha\mu_{ik}^2D_{ik}^2$, only rescales the FCM functional, so the labeled minority is outweighed. The paper’s rule $\alpha=N/N_b$ (`alpha="auto"`, with $N_b$ labeled samples) gives such a large weight when labels are scarce.

```Python
# [snippet:scan]
fractions = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3)
alphas = (0.0, 0.3, 1.0, 3.0, 10.0, "auto")
ari = [np.zeros](https://numpy.org/doc/stable/reference/generated/numpy.zeros.html#numpy.zeros)((len(alphas), len(fractions)))
for j, frac in enumerate(fractions):
    yp = [make_partial_labels](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.make_partial_labels.html#fuzzyclust.semisupervised.make_partial_labels)(y, fraction=frac, random_state=0)
    for i, alpha in enumerate(alphas):
        model = [SemiSupervisedFCM](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.SemiSupervisedFCM.html#fuzzyclust.semisupervised.SemiSupervisedFCM)(n_clusters=2, alpha=alpha, random_state=0).fit(X, yp)
        ari[i, j] = [adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(y, model.labels_)
# [/snippet:scan]

fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(7.5, 3.8))
for i, alpha in enumerate(alphas):
    name = r"$\alpha=N/N_b$ (auto)" if alpha == "auto" else rf"$\alpha={alpha:g}$"
    ax.plot(100 * [np.asarray](https://numpy.org/doc/stable/reference/generated/numpy.asarray.html#numpy.asarray)(fractions), ari[i], "o-", color=[PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[i % len([PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE))], label=name)
ax.set_xscale("log")
ax.set_xticks(100 * [np.asarray](https://numpy.org/doc/stable/reference/generated/numpy.asarray.html#numpy.asarray)(fractions))
ax.set_xticklabels([f"{100 * f:g}" for f in fractions])
ax.set_xlabel("labeled samples (%)")
ax.set_ylabel("ARI with the true bars")
ax.set_title("Effect of the label fraction and of the weight $\\alpha$")
ax.legend(frameon=False, fontsize=8, ncol=2)
ax.grid(True, color="0.9")
for alpha, row in zip(alphas, ari, strict=True):
    print(f"alpha = {alpha!s:>4}: " + "  ".join(f"{v:.2f}" for v in row))

```

![Effect of the label fraction and of the weight $\alpha$](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_01_ssfcm_partial_labels_003.png)

```
alpha =  0.0: 0.39  0.39  0.39  0.39  0.39  0.39
alpha =  0.3: 0.38  0.45  0.52  0.61  0.67  0.77
alpha =  1.0: 0.38  0.46  0.55  0.64  0.72  0.77
alpha =  3.0: 0.37  0.46  0.50  0.58  0.67  0.69
alpha = 10.0: 0.37  0.44  0.42  0.46  0.56  0.53
alpha = auto: 0.37  0.43  0.41  0.46  0.62  0.69

```

**Take-away.** A few labels steer fuzzy c-means because they act on the shared prototypes: with 10 % labeled samples the ARI rises from 0.39 to about 0.6, and with 30 % to 0.77. The boundary turns from the variance-driven split toward the intended one, although the bars remain a hard case for a spherical prototype. For the weight $\alpha$, more is not better: the supervision term vanishes once the labeled memberships match their labels, so moderate weights around one turn the partition most, whereas the paper’s rule $\alpha=N/N_b$ gives a large weight, and no better result, when labels are scarce. Start the prototypes from the labels (the default), because a random start that ties a cluster to the wrong class makes supervision fight the geometry.

**Total running time of the script:** (0 minutes 0.682 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
