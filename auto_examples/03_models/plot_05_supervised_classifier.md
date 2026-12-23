> A classical fuzzy classifier has one rule per class and a crisp class label as its consequent, so every class must be a single compact region. Abonyi and Szeifert proposed rules of the form

Source: https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/03_models/plot_05_supervised_classifier.html

# Supervised fuzzy clustering: classifier rules that carry class probabilities

A classical fuzzy classifier has one rule per class and a crisp class label as its consequent, so every class must be a single compact region. Abonyi and Szeifert proposed rules of the form

$$
r_i:\ \text{If } x_1 \text{ is } A_{i1}(x_1) \text{ and } \dots \text{ then }
\hat y = c_1 \text{ with } P(c_1\mid r_i),\ \dots,\ \hat y = c_C \text{ with } P(c_C\mid r_i)\ [w_i],
$$

so that a rule may describe several classes and a class may be covered by several rules. The classifier is a Bayes classifier whose class-conditional densities are Gaussian mixtures. The rules are identified by *supervised* Gath–Geva-type clustering, whose distance multiplies the Gaussian density of the input by the probability that the cluster describes the class of the sample. This example uses a two-class problem in which each class consists of two blobs (an XOR layout); one rule per class cannot work, but four rules can. The example shows the decision regions, the class probabilities of the rules, and the effect of the number of rules and of the variance regularization, and it applies the Fisher interclass-separability feature selection of the paper to the wine data.

```Python
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import [cross_val_score](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_score.html#sklearn.model_selection.cross_val_score)

from fuzzyclust.datasets import [load_wine](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.datasets.load_wine.html#fuzzyclust.datasets.load_wine)
from fuzzyclust.models import (
    [SupervisedFuzzyClassifier](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.SupervisedFuzzyClassifier.html#fuzzyclust.models.SupervisedFuzzyClassifier),
    [make_two_class_overlap](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.make_two_class_overlap.html#fuzzyclust.models.make_two_class_overlap),
    [plot_decision_regions](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.plot_decision_regions.html#fuzzyclust.models.plot_decision_regions),
    [plot_membership_functions](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.plot_membership_functions.html#fuzzyclust.models.plot_membership_functions),
    [select_features_by_separability](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.select_features_by_separability.html#fuzzyclust.models.select_features_by_separability),
)
from fuzzyclust.plotting import [PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)

X, y = [make_two_class_overlap](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.make_two_class_overlap.html#fuzzyclust.models.make_two_class_overlap)(n_samples=400, spread=0.6, random_state=0)

```

## Two rules versus four rules

```Python
# [snippet:fit]
clf2 = [SupervisedFuzzyClassifier](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.SupervisedFuzzyClassifier.html#fuzzyclust.models.SupervisedFuzzyClassifier)(n_clusters=2, random_state=0).fit(X, y)
clf4 = [SupervisedFuzzyClassifier](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.SupervisedFuzzyClassifier.html#fuzzyclust.models.SupervisedFuzzyClassifier)(n_clusters=4, random_state=0).fit(X, y)
print(f"training accuracy: 2 rules {clf2.score(X, y):.3f}, 4 rules {clf4.score(X, y):.3f}")
print(clf4.rule_base().round(3).to_string(index=False))
# [/snippet:fit]

fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 2, figsize=(11, 4.8), sharey=True)
for ax, clf, name in zip(axes, (clf2, clf4), ("two rules", "four rules"), strict=True):
    [plot_decision_regions](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.plot_decision_regions.html#fuzzyclust.models.plot_decision_regions)(clf, X, y, ax=ax)
    ax.set_title(f"{name}: accuracy {clf.score(X, y):.2f}")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

![two rules: accuracy 0.70, four rules: accuracy 0.94](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_05_supervised_classifier_001.png)

```
training accuracy: 2 rules 0.703, 4 rules 0.938
 rule  weight  prior  x1 center  x1 sigma  x2 center  x2 sigma  P(0)  P(1)
    1   0.120  0.242     -1.569     0.556     -0.099     0.578   1.0   0.0
    2   0.108  0.212     -0.184     0.560      1.471     0.559   0.0   1.0
    3   0.120  0.252      1.462     0.560      0.009     0.599   1.0   0.0
    4   0.123  0.282     -0.022     0.579     -1.529     0.629   0.0   1.0

```

With two rules, the clustering has to cover each class with one Gaussian. The best it can do is one rule on a blob of class 0 and one broad rule in the middle whose consequent is a mixture of both classes (`P(0)` and `P(1)` far from 0 and 1), so the accuracy is poor. With four rules, every blob gets its own rule with a nearly pure consequent, and the decision boundary follows the XOR pattern. The dashed ellipses are the $\pm\sigma_{ij}$ extents of the antecedent sets.

## Posterior class probabilities

The classifier outputs $P(c_j\mid\mathbf{x})=\sum_i\beta_i(\mathbf{x})P(c_j\mid r_i)/\sum_i\beta_i(\mathbf{x})$. The posterior of class 1 is shown together with the membership functions of the four rules on the two features.

```Python
fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(6.2, 4.8))
[plot_decision_regions](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.plot_decision_regions.html#fuzzyclust.models.plot_decision_regions)(clf4, X, y, ax=ax, proba_class=1, show_rules=False)
ax.set_title("Posterior probability of class 1 and the 0.5 decision boundary")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(2, 1, figsize=(7, 4.6))
[plot_membership_functions](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.plot_membership_functions.html#fuzzyclust.models.plot_membership_functions)(clf4, X=X, axes=axes)
axes[0].set_title("Antecedent sets of the four rules (one Gaussian per rule and feature)")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

- ![Posterior probability of class 1 and the 0.5 decision boundary](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_05_supervised_classifier_002.png)- ![Antecedent sets of the four rules (one Gaussian per rule and feature)](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_05_supervised_classifier_003.png)Two rules are centered near $x_1=\pm1.5$ with $x_2\approx0$ (class 0) and two near $x_2=\pm1.5$ with $x_1\approx0$ (class 1), so the sets on each feature come in pairs, as the XOR structure requires.

## Parameter study: number of rules and variance regularization

The number of rules $R$ is scanned with 5-fold cross-validation. The exponential distance of Gath–Geva-type algorithms tends to shrink a rule onto a few samples when $R$ is large. The variance regularization `gamma` counteracts this by shrinking every antecedent variance toward the variance of the feature.

```Python
# [snippet:scan]
rows = 
for R in (2, 3, 4, 5, 6, 8, 12):
    for gamma in (0.0, 0.1):
        clf = [SupervisedFuzzyClassifier](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.SupervisedFuzzyClassifier.html#fuzzyclust.models.SupervisedFuzzyClassifier)(n_clusters=R, gamma=gamma, random_state=0)
        acc = [cross_val_score](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_score.html#sklearn.model_selection.cross_val_score)(clf, X, y, cv=5)
        rows.append({"rules": R, "gamma": gamma, "cv accuracy": acc.mean(), "std": acc.std()})
scan = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows)
# [/snippet:scan]
print(scan.round(3).to_string(index=False))

fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(6, 4))
for i, (gamma, sub) in enumerate(scan.groupby("gamma")):
    ax.errorbar(sub["rules"], sub["cv accuracy"], yerr=sub["std"], fmt="o-", color=[PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[i], capsize=3,
                label=f"gamma = {gamma}")
ax.set_xlabel("number of rules $R$")
ax.set_ylabel("5-fold CV accuracy")
ax.set_title("More rules than classes are needed; regularization helps for many rules")
ax.legend(frameon=False, fontsize=8)
ax.grid(True, color="0.9")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

![More rules than classes are needed; regularization helps for many rules](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_05_supervised_classifier_004.png)

```
rules  gamma  cv accuracy   std
    2    0.0        0.702 0.040
    2    0.1        0.718 0.046
    3    0.0        0.840 0.114
    3    0.1        0.828 0.132
    4    0.0        0.935 0.017
    4    0.1        0.940 0.020
    5    0.0        0.938 0.018
    5    0.1        0.940 0.020
    6    0.0        0.932 0.020
    6    0.1        0.940 0.020
    8    0.0        0.933 0.017
    8    0.1        0.940 0.020
   12    0.0        0.920 0.020
   12    0.1        0.940 0.020

```

## Feature selection by interclass separability (wine data)

The paper selects features with a modified Fisher criterion computed from the clusters: $J=\det\mathbf{F}_B/\det\mathbf{F}_W$ with the between-rule scatter $\mathbf{F}_B$ and the within-rule scatter $\mathbf{F}_W$. The feature whose removal lowers $J$ least is deleted, the classifier is re-identified, and so on; the training accuracy shows where to stop. With three rules, the wine data (178 wines, 13 attributes, 3 cultivars) are classified almost perfectly, and five features suffice, as in the paper.

```Python
wine = [load_wine](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.datasets.load_wine.html#fuzzyclust.datasets.load_wine)()

# [snippet:features]
selected, eliminated, history = [select_features_by_separability](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.select_features_by_separability.html#fuzzyclust.models.select_features_by_separability)(
    wine.data, wine.target, n_features_to_select=3, n_clusters=3, random_state=0
)
# [/snippet:features]
history["removed feature"] = ["-"] + [wine.feature_names[j] for j in eliminated]
print(history[["n_features", "removed feature", "separability", "accuracy"]].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
print("features kept:", [wine.feature_names[j] for j in selected])

fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(6.5, 4))
ax.plot(history["n_features"], history["accuracy"], "o-", color=[PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[0])
for _, row in history.iterrows():
    if row["removed feature"] != "-":
        ax.annotate(row["removed feature"], (row["n_features"], row["accuracy"]), textcoords="offset points",
                    xytext=(3, 6), fontsize=7, rotation=30)
ax.set_xlabel("number of features")
ax.set_ylabel("training accuracy (3 rules)")
ax.set_title("Backward elimination of wine attributes by interclass separability")
ax.invert_xaxis()
ax.grid(True, color="0.9")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

![Backward elimination of wine attributes by interclass separability](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_05_supervised_classifier_005.png)

```
 n_features              removed feature  separability  accuracy
         13                            -      5.43e+05     0.989
         12                    magnesium      7.59e+07     0.978
         11            alcalinity_of_ash      5.93e+08     0.972
         10                   malic_acid      4.71e+08     0.961
          9              color_intensity      2.68e+08     0.966
          8                      proline      7.77e+07     0.949
          7              proanthocyanins      1.72e+07     0.961
          6                total_phenols       2.5e+06     0.955
          5 od280/od315_of_diluted_wines      2.54e+05     0.972
          4                          ash       1.4e+04     0.961
          3                          hue           370     0.893
features kept: ['alcohol', 'flavanoids', 'nonflavanoid_phenols']

```

**Take-away.** Letting a rule carry a probability for every class decouples the number of rules from the number of classes. The rule base is a Gaussian-mixture Bayes classifier that handles classes made of several groups and overlapping classes alike. Supervised clustering identifies it in one pass by including the class term in the distance. Choose the number of rules by cross-validation, regularize the variances when many rules are used, and prune the features with the separability criterion; a compact classifier with a few rules on a few attributes is usually as accurate as the full one.

**Total running time of the script:** (0 minutes 4.126 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
