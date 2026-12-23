> Every estimator of fuzzyclust follows the scikit-learn conventions, so it works with the usual tooling: Pipeline, set_output(transform="pandas"), clone(), GridSearchCV, pickling, and so on.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_08_sklearn_pandas_workflow.html

# Working with pandas and scikit-learn: pipelines, DataFrames, and model selection

Every estimator of `fuzzyclust` follows the scikit-learn conventions, so it works with the usual tooling: [`Pipeline`](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html#sklearn.pipeline.Pipeline), `set_output(transform="pandas")`, [`clone()`](https://scikit-learn.org/stable/modules/generated/sklearn.base.clone.html#sklearn.base.clone), [`GridSearchCV`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html#sklearn.model_selection.GridSearchCV), pickling, and so on. Feature names of a [`pandas.DataFrame`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame) are stored in `feature_names_in_`, and the distance matrix returned by `transform` can itself be a DataFrame.

```Python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import [GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html#sklearn.model_selection.GridSearchCV)
from sklearn.pipeline import [Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html#sklearn.pipeline.Pipeline)
from sklearn.preprocessing import [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html#sklearn.preprocessing.StandardScaler)

from fuzzyclust import FCM, GK
from fuzzyclust.datasets import [load_iris](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.datasets.load_iris.html#fuzzyclust.datasets.load_iris)
from fuzzyclust.validity import [validity_indices](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.validity_indices.html#fuzzyclust.validity.validity_indices)

iris = [load_iris](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.datasets.load_iris.html#fuzzyclust.datasets.load_iris)()
df = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(iris.data, columns=iris.feature_names)
print(df.head())

```

```
   sepal length (cm)  sepal width (cm)  petal length (cm)  petal width (cm)
0                5.1               3.5                1.4               0.2
1                4.9               3.0                1.4               0.2
2                4.7               3.2                1.3               0.2
3                4.6               3.1                1.5               0.2
4                5.0               3.6                1.4               0.2

```

A pipeline of scaling and GK. `set_output` makes `transform` return a DataFrame whose columns are named after the clusters.

```Python
pipe = [Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html#sklearn.pipeline.Pipeline)([("scale", [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html#sklearn.preprocessing.StandardScaler)()), ("gk", GK(n_clusters=3, random_state=0))])
pipe.set_output(transform="pandas")
pipe.fit(df)
distances = pipe.transform(df)
print(distances.head().round(3))
print("feature names seen by GK:", list(pipe["gk"].feature_names_in_))

```

```
   dist_cluster_0  dist_cluster_1  dist_cluster_2
0           0.144           3.882           2.430
1           0.364           3.413           1.978
2           0.264           3.569           2.106
3           0.315           3.300           1.998
4           0.193           3.941           2.510
feature names seen by GK: ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']

```

The memberships as a DataFrame, with the species attached and averaged per species:

```Python
U = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(pipe.predict_proba(df), columns=[f"cluster {i + 1}" for i in range(3)])
U["species"] = [pd.Categorical.from_codes](https://pandas.pydata.org/docs/reference/api/pandas.Categorical.from_codes.html#pandas.Categorical.from_codes)(iris.target, iris.target_names)
print(U.groupby("species", observed=True).mean().round(3))

```

```
            cluster 1  cluster 2  cluster 3
species
setosa          0.947      0.014      0.039
versicolor      0.024      0.252      0.724
virginica       0.013      0.701      0.285

```

## Model selection with `GridSearchCV`

Clustering has no ground truth, but any validity index can serve as the scoring function. Here we select $c$ and $m$ of FCM by the Xie–Beni index (lower is better, hence the negative sign), computed with the estimator’s `predict_proba` on held-out folds.

```Python
def neg_xie_beni(estimator, X):
    fcm = estimator[-1]
    Xs = estimator[:-1].transform(X)
    U = fcm.predict_proba(Xs)
    return -[validity_indices](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.validity_indices.html#fuzzyclust.validity.validity_indices)(Xs, U, fcm.cluster_centers_, m=fcm.m, indices=["XB"])["XB"]

grid = [GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html#sklearn.model_selection.GridSearchCV)(
    [Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html#sklearn.pipeline.Pipeline)([("scale", [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html#sklearn.preprocessing.StandardScaler)()), ("fcm", FCM(random_state=0))]),
    param_grid={"fcm__n_clusters": [2, 3, 4, 5], "fcm__m": [1.5, 2.0, 2.5]},
    scoring=neg_xie_beni,
    cv=3,
)
grid.fit(df)
print("best parameters:", grid.best_params_)
res = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(grid.cv_results_)
pivot = res.pivot(index="param_fcm__n_clusters", columns="param_fcm__m", values="mean_test_score")
print((-pivot).round(3))  # Xie–Beni values

```

```
best parameters: {'fcm__m': 2.5, 'fcm__n_clusters': 2}
param_fcm__m             1.5    2.0    2.5
param_fcm__n_clusters
2                      1.206  0.935  0.723
3                      2.187  1.841  1.275
4                      3.426  2.186  1.230
5                      3.558  2.645  2.031

```

```Python
fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(5.5, 4))
for m in pivot.columns:
    ax.plot(pivot.index, -pivot[m], marker="o", label=f"m = {m}")
ax.set_xlabel("number of clusters $c$")
ax.set_ylabel("Xie–Beni index (held-out)")
ax.set_xticks(pivot.index)
ax.legend(frameon=False)
ax.grid(True, color="0.9")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

![plot 08 sklearn pandas workflow](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_08_sklearn_pandas_workflow_001.png)

The XB index favors two clusters on iris (setosa versus the rest), a well-known property of the data set: versicolor and virginica overlap in feature space. Validity indices measure geometric separation, not agreement with external labels.

Finally, the fitted pipeline can be saved with `pickle` or `joblib` like any other scikit-learn object:

```Python
import io
import pickle

buf = [io.BytesIO](https://docs.python.org/3/library/io.html#io.BytesIO)()
[pickle.dump](https://docs.python.org/3/library/pickle.html#pickle.dump)(pipe, buf)
restored = [pickle.loads](https://docs.python.org/3/library/pickle.html#pickle.loads)(buf.getvalue())
print("pickle round trip ok:", [np.allclose](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html#numpy.allclose)(restored.predict_proba(df), pipe.predict_proba(df)))

```

```
pickle round trip ok: True

```

## Parameter study: the scoring index and the folds decide the “best” model

Without ground truth, the scoring function *is* the model-selection criterion, so the grid search is repeated with several validity indices as scorers and with three and five folds. Two details matter in practice. First, the iris rows are sorted by species, so the folds must be shuffled (`KFold(shuffle=True)`): an unshuffled fold made of one species gives a single predicted cluster and an undefined silhouette. Second, the indices that measure fuzziness (PC) or compactness relative to separation (XB, S) agree on two clusters, whereas the fuzzy hypervolume, which estimates one covariance per cluster from 30–50 held-out samples, changes its verdict with the number of folds.

```Python
# [snippet:scoring_scan]
from sklearn.model_selection import [KFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html#sklearn.model_selection.KFold)

def index_scorer(index, sign):
    def score(estimator, X):
        fcm = estimator[-1]
        Xs = estimator[:-1].transform(X)
        U = fcm.predict_proba(Xs)
        return sign * [validity_indices](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.validity_indices.html#fuzzyclust.validity.validity_indices)(Xs, U, fcm.cluster_centers_, m=fcm.m, indices=[index])[index]

    return score

scoring = {"XB": index_scorer("XB", -1), "S": index_scorer("S", -1), "SIL": index_scorer("SIL", +1),
           "PC": index_scorer("PC", +1), "FHV": index_scorer("FHV", -1)}
best = {}
for n_folds in (3, 5):
    search = [GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html#sklearn.model_selection.GridSearchCV)(
        [Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html#sklearn.pipeline.Pipeline)([("scale", [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html#sklearn.preprocessing.StandardScaler)()), ("fcm", FCM(random_state=0))]),
        param_grid={"fcm__n_clusters": [2, 3, 4, 5], "fcm__m": [1.5, 2.0, 2.5]},
        scoring=scoring, refit=False, cv=[KFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html#sklearn.model_selection.KFold)(n_folds, shuffle=True, random_state=0),
    ).fit(df)
    res = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(search.cv_results_)
    for name in scoring:
        i = res[f"mean_test_{name}"].idxmax()
        best[(name, f"{n_folds} folds")] = f"c = {res.loc[i, 'param_fcm__n_clusters']}, m = {res.loc[i, 'param_fcm__m']}"
# [/snippet:scoring_scan]
print("best (c, m) per scoring index and number of folds:")
print([pd.Series](https://pandas.pydata.org/docs/reference/api/pandas.Series.html#pandas.Series)(best).unstack())

```

```
best (c, m) per scoring index and number of folds:
            3 folds         5 folds
FHV  c = 2, m = 1.5  c = 5, m = 1.5
PC   c = 2, m = 1.5  c = 2, m = 1.5
S    c = 2, m = 2.0  c = 2, m = 2.0
SIL  c = 2, m = 1.5  c = 2, m = 1.5
XB   c = 2, m = 2.5  c = 2, m = 2.5

```

## Take-away

Because the estimators follow the scikit-learn contract, scaling, fitting, membership prediction, and persistence compose without glue code, and DataFrames keep feature and cluster names attached to the numbers. The same contract makes model selection with `GridSearchCV` possible, but the user has to supply the criterion: a validity index evaluated with `predict_proba` on held-out folds. The outcome depends on that choice (the geometric indices pick the two-group structure of iris, while the hypervolume needs more data than small folds provide) and on sensible folds (shuffle sorted data). Treat the search as a consistent way to rank candidates, not as a replacement for inspecting the partitions.

**Total running time of the script:** (0 minutes 1.589 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
