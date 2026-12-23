> A single run of fuzzy c-means depends on its random start, on the sample it saw and on the features it used. A cluster ensemble fits a library of such runs and combines them.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_05_ensemble_consensus.html

# Consensus of soft clusterings: a library beats a single run

A single run of fuzzy c-means depends on its random start, on the sample it saw and on the features it used. A *cluster ensemble* fits a library of such runs and combines them. Soft partitions are combined through the *co-association matrix*: the library average of the similarity of two objects’ membership vectors, which needs no matching of cluster labels between the members and works even when the members have different numbers of clusters. A consensus function then partitions the objects from this matrix: fuzzy c-means on its rows, spectral partitioning, evidence accumulation (hierarchical clustering of $1-s_{kl}$), the soft meta-clustering algorithm sMCLA or information-theoretic k-means (Punera and Ghosh; Strehl and Ghosh; Fred and Jain).

The data are four overlapping Gaussian groups in six dimensions. Every member sees only two random features and 30 % of the samples, so each member is a weak, noisy clusterer, which is the situation in which ensembles pay off.

```Python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import [adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)

from fuzzyclust.cluster import [FCM](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.cluster.FCM.html#fuzzyclust.cluster.FCM)
from fuzzyclust.ensemble import (
    [FuzzyClusterEnsemble](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.FuzzyClusterEnsemble.html#fuzzyclust.ensemble.FuzzyClusterEnsemble),
    [make_overlapping_blobs](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.make_overlapping_blobs.html#fuzzyclust.ensemble.make_overlapping_blobs),
    [plot_coassociation](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.plot_coassociation.html#fuzzyclust.ensemble.plot_coassociation),
    [stability_curve](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.stability_curve.html#fuzzyclust.ensemble.stability_curve),
)
from fuzzyclust.plotting import [PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)
from fuzzyclust.validity import [fuzzy_adjusted_rand_index](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.fuzzy_adjusted_rand_index.html#fuzzyclust.validity.fuzzy_adjusted_rand_index)

X, y = [make_overlapping_blobs](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.make_overlapping_blobs.html#fuzzyclust.ensemble.make_overlapping_blobs)(n_clusters=4, n_features=6, separation=3.0, random_state=0)

```

## Twenty weak members and their consensus

The members reach a mean ARI below 0.4, the best of them below 0.8; the consensus of the twenty reaches about 0.86. It is better than every single member, because the members err in different directions and the co-association averages out their errors. The reordered co-association matrix shows the four groups as dark diagonal blocks.

```Python
# [snippet:fit]
ens = [FuzzyClusterEnsemble](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.FuzzyClusterEnsemble.html#fuzzyclust.ensemble.FuzzyClusterEnsemble)(n_clusters=4, n_estimators=20, sample_fraction=0.3, feature_fraction=0.34,
                           consensus="fcm", random_state=0).fit(X)
members = [[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(y, U.argmax(axis=1)) for U in ens.base_memberships_]
print(f"members: mean ARI = {[np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)(members):.2f}, best = {[np.max](https://numpy.org/doc/stable/reference/generated/numpy.max.html#numpy.max)(members):.2f};  "
      f"consensus ARI = {[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(y, ens.labels_):.2f}")
# [/snippet:fit]
full = [FCM](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.cluster.FCM.html#fuzzyclust.cluster.FCM)(n_clusters=4, random_state=0).fit(X)
print(f"for comparison, FCM on all samples and all six features: ARI = {[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(y, full.labels_):.2f}")

fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 2, figsize=(11, 4.2))
axes[0].hist(members, bins=[np.linspace](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html#numpy.linspace)(0, 1, 21), color="0.7", edgecolor="white", label="20 members")
axes[0].axvline([adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(y, ens.labels_), color=[PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[1], lw=2.2, label="consensus")
axes[0].axvline([np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)(members), color="0.3", lw=1.2, ls="--", label="member mean")
axes[0].set_xlabel("ARI with the true groups")
axes[0].set_ylabel("number of members")
axes[0].set_title("Weak members (2 features, 30 % of samples)")
axes[0].legend(frameon=False, fontsize=8)
[plot_coassociation](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.plot_coassociation.html#fuzzyclust.ensemble.plot_coassociation)(ens, ax=axes[1])
axes[1].set_title("Co-association, ordered by the consensus")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

![Weak members (2 features, 30 % of samples), Co-association, ordered by the consensus](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_05_ensemble_consensus_001.png)

```
members: mean ARI = 0.37, best = 0.77;  consensus ARI = 0.86
for comparison, FCM on all samples and all six features: ARI = 0.91

```

## Parameter study I: library size and consensus function

We record the ARI of the consensus for libraries of 1 to 20 members and the five consensus functions (mean over two random seeds). One member is as weak as any; the first three to ten members bring most of the gain, after which the curves flatten. The consensus functions behave alike; sMCLA, which groups the clusters of the members instead of the objects, stays a few points behind from ten members on.

```Python
# [snippet:library]
sizes = (1, 3, 10, 20)
functions = ("fcm", "spectral", "hierarchical", "smcla", "itk")
curve = {f: [np.zeros](https://numpy.org/doc/stable/reference/generated/numpy.zeros.html#numpy.zeros)(len(sizes)) for f in functions}
for f in functions:
    for j, Q in enumerate(sizes):
        curve[f][j] = [np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)([
            [adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(y, [FuzzyClusterEnsemble](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.FuzzyClusterEnsemble.html#fuzzyclust.ensemble.FuzzyClusterEnsemble)(
                n_clusters=4, n_estimators=Q, sample_fraction=0.3, feature_fraction=0.34, consensus=f,
                random_state=seed).fit(X).labels_)
            for seed in range(2)
        ])
# [/snippet:library]

fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(7.5, 3.8))
for i, f in enumerate(functions):
    ax.plot(sizes, curve[f], "o-", color=[PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[i], label=f)
ax.axhline([np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)(members), color="0.5", ls="--", lw=1, label="mean member")
ax.set_xscale("log")
ax.set_xticks(sizes)
ax.set_xticklabels(sizes)
ax.set_xlabel("library size $Q$")
ax.set_ylabel("ARI of the consensus")
ax.set_title("Consensus quality versus library size")
ax.legend(frameon=False, fontsize=8, ncol=2)
ax.grid(True, color="0.9")

```

![Consensus quality versus library size](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_05_ensemble_consensus_002.png)

## Parameter study II: stability of the consensus

Accuracy needs ground truth; *reproducibility* does not. On ten overlapping groups in the plane, FCM with ten clusters falls into different local optima from different starts, so two runs disagree. [`stability_curve()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.stability_curve.html#fuzzyclust.ensemble.stability_curve) fits several independent ensembles per library size and compares their consensus partitions in pairs with the fuzzy adjusted Rand index ([`fuzzyclust.validity.fuzzy_adjusted_rand_index()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.fuzzy_adjusted_rand_index.html#fuzzyclust.validity.fuzzy_adjusted_rand_index)). The agreement between repeated consensus partitions rises with the library size, so the ensemble turns an unstable clusterer into a reproducible one.

```Python
X10, y10 = [make_overlapping_blobs](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.make_overlapping_blobs.html#fuzzyclust.ensemble.make_overlapping_blobs)(n_clusters=10, separation=2.5, box=10.0, n_samples_per_cluster=25,
                                  random_state=0)
# [snippet:stability]
table = [stability_curve](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.stability_curve.html#fuzzyclust.ensemble.stability_curve)(X10, n_estimators_grid=(1, 3, 10, 20), n_repeats=5, n_clusters=10,
                        random_state=0, index=[fuzzy_adjusted_rand_index](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.fuzzy_adjusted_rand_index.html#fuzzyclust.validity.fuzzy_adjusted_rand_index))
print(table.round(3))
# [/snippet:stability]

fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(7.5, 3.6))
ax.errorbar(table.index, table["mean"], yerr=table["std"], fmt="o-", color=[PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[0], capsize=3)
ax.set_xscale("log")
ax.set_xticks(table.index)
ax.set_xticklabels(table.index)
ax.set_xlabel("library size $Q$")
ax.set_ylabel("fuzzy ARI between repeats")
ax.set_title("Reproducibility of the consensus (ten overlapping groups)")
ax.grid(True, color="0.9")

```

![Reproducibility of the consensus (ten overlapping groups)](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_05_ensemble_consensus_003.png)

```
               mean    std
n_estimators
1             0.616  0.257
3             0.724  0.060
10            0.836  0.049
20            0.860  0.044

```

**Take-away.** An ensemble of weak, noisy fuzzy clusterings is combined through their co-association matrix, which compares only co-memberships and therefore needs no matching of clusters between the members. The consensus is better than every member here, most of the gain arrives with the first three to ten members, and the consensus functions agree closely. Beyond accuracy, the ensemble makes the result reproducible: repeated consensus partitions agree far more than repeated single runs of an algorithm with many local optima.

**Total running time of the script:** (0 minutes 10.184 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
