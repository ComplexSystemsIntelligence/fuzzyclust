> Fuzzy clustering of incomplete data. Real data sets have holes: sensors fail, questionnaires are left blank, records are merged from sources that do not measure the same things.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/incomplete.html

# `fuzzyclust.incomplete`

Fuzzy clustering of incomplete data.

Real data sets have holes: sensors fail, questionnaires are left blank, records are merged from sources that do not measure the same things. This sub-package implements the four strategies of Hathaway and Bezdek (2001) for running fuzzy c-means on data with missing values (`NaN`):

- [`IncompleteFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.IncompleteFCM.html#fuzzyclust.incomplete.IncompleteFCM) – `strategy="wds"` (whole-data: drop incomplete samples), `"pds"` (partial distances), `"ocs"` (optimal completion: missing values become optimization variables), `"nps"` (nearest prototype);

- [`partial_distances()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.partial_distances.html#fuzzyclust.incomplete.partial_distances) – the partial distance of Dixon (1979) behind PDS and the classification of incomplete samples;

- [`make_mcar()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.make_mcar.html#fuzzyclust.incomplete.make_mcar), [`make_incomplete_blobs()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.make_incomplete_blobs.html#fuzzyclust.incomplete.make_incomplete_blobs) – plant values missing completely at random;

- [`plot_incomplete_clusters()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.plot_incomplete_clusters.html#fuzzyclust.incomplete.plot_incomplete_clusters), [`plot_imputation()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.plot_imputation.html#fuzzyclust.incomplete.plot_imputation) – matplotlib helpers.

Fuzzy c-means with missing values: whole-data, partial-distance, optimal-completion and nearest-prototype strategies.

## Classes

| [`IncompleteFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.IncompleteFCM.html#fuzzyclust.incomplete.IncompleteFCM)([n_clusters, m, strategy, ...]) | Fuzzy c-means clustering of incomplete data (Hathaway and Bezdek, 2001). |
|---|---|

## Functions

| [`partial_distances`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.partial_distances.html#fuzzyclust.incomplete.partial_distances)(X, V) | Squared *partial distances*of (incomplete) samples to prototypes. |
|---|---|
| [`make_mcar`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.make_mcar.html#fuzzyclust.incomplete.make_mcar)(X[, missing_rate, random_state, ...]) | Remove values *missing completely at random* (MCAR) from a data matrix. |
| [`make_incomplete_blobs`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.make_incomplete_blobs.html#fuzzyclust.incomplete.make_incomplete_blobs)([n_clusters, ...]) | Isotropic Gaussian clusters with values missing completely at random. |
| [`plot_incomplete_clusters`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.plot_incomplete_clusters.html#fuzzyclust.incomplete.plot_incomplete_clusters)(X_completed, ...[, ...]) | Scatter plot of a clustering of incomplete 2-D data at the completed coordinates. |
| [`plot_imputation`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.plot_imputation.html#fuzzyclust.incomplete.plot_imputation)(X_true, X_completed, mask[, ...]) | Imputed against true values of the missing entries, one color per feature. |

## Constants

| [`STRATEGIES`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.STRATEGIES.html#fuzzyclust.incomplete.STRATEGIES) | Built-in immutable sequence. |
|---|---|
