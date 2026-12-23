> Clustering with partial supervision. Unsupervised clustering finds the structure the distance suggests, which is not always the structure the user means. This sub-package lets a little knowledge steer the partition:

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/semisupervised.html

# `fuzzyclust.semisupervised`

Clustering with partial supervision.

Unsupervised clustering finds the structure the *distance* suggests, which is not always the structure the *user* means. This sub-package lets a little knowledge steer the partition:

- [`SemiSupervisedFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.SemiSupervisedFCM.html#fuzzyclust.semisupervised.SemiSupervisedFCM) – fuzzy c-means with partial supervision (Pedrycz and Waletzky, 1997): a few labeled samples (`y==-1` marks the unlabeled ones) pull the prototypes toward the classes;

- [`PairwiseConstrainedFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.PairwiseConstrainedFCM.html#fuzzyclust.semisupervised.PairwiseConstrainedFCM) – pairwise-constrained competitive agglomeration, PCCA (Grira, Crucianu and Boujemaa, 2006): must-link and cannot-link pairs are penalized when violated, optionally with the competitive agglomeration term that lets the number of clusters shrink;

- [`constraint_satisfaction()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.constraint_satisfaction.html#fuzzyclust.semisupervised.constraint_satisfaction), [`check_pairwise_constraints()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.check_pairwise_constraints.html#fuzzyclust.semisupervised.check_pairwise_constraints) – utilities for pairwise constraints;

- [`make_partially_labeled_pair()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.make_partially_labeled_pair.html#fuzzyclust.semisupervised.make_partially_labeled_pair), [`make_partial_labels()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.make_partial_labels.html#fuzzyclust.semisupervised.make_partial_labels), [`make_pairwise_constraints()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.make_pairwise_constraints.html#fuzzyclust.semisupervised.make_pairwise_constraints) – data generators;

- [`plot_label_propagation()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.plot_label_propagation.html#fuzzyclust.semisupervised.plot_label_propagation), [`plot_pairwise_constraints()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.plot_pairwise_constraints.html#fuzzyclust.semisupervised.plot_pairwise_constraints) – matplotlib helpers.

Semi-supervised FCM and pairwise-constrained fuzzy clustering.

## Classes

| [`SemiSupervisedFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.SemiSupervisedFCM.html#fuzzyclust.semisupervised.SemiSupervisedFCM)([n_clusters, alpha, m, ...]) | Fuzzy c-means with partial supervision (Pedrycz and Waletzky, 1997). |
|---|---|
| [`PairwiseConstrainedFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.PairwiseConstrainedFCM.html#fuzzyclust.semisupervised.PairwiseConstrainedFCM)([n_clusters, alpha, ...]) | Fuzzy clustering with pairwise constraints, PCCA (Grira, Crucianu, and Boujemaa). |

## Functions

| [`check_pairwise_constraints`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.check_pairwise_constraints.html#fuzzyclust.semisupervised.check_pairwise_constraints)([must_link, ...]) | Validate lists of pairwise constraints and return them as integer arrays `(n_pairs,2)`. |
|---|---|
| [`constraint_satisfaction`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.constraint_satisfaction.html#fuzzyclust.semisupervised.constraint_satisfaction)(labels[, must_link, ...]) | Fraction of satisfied must-link and cannot-link pairs under hard `labels`. |
| [`make_partially_labeled_pair`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.make_partially_labeled_pair.html#fuzzyclust.semisupervised.make_partially_labeled_pair)([n_samples, ...]) | Two long parallel groups whose *natural* split disagrees with the classes. |
| [`make_partial_labels`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.make_partial_labels.html#fuzzyclust.semisupervised.make_partial_labels)(y[, fraction, ...]) | Hide most labels of `y`: keep a random subset, set the rest to `-1`. |
| [`make_pairwise_constraints`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.make_pairwise_constraints.html#fuzzyclust.semisupervised.make_pairwise_constraints)(y[, n_must_link, ...]) | Draw random must-link and cannot-link pairs consistent with the labels `y`. |
| [`plot_label_propagation`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.plot_label_propagation.html#fuzzyclust.semisupervised.plot_label_propagation)(X, y_partial[, ...]) | Labeled seeds as large black-edged markers, the rest colored by the cluster they were pulled into. |
| [`plot_pairwise_constraints`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.plot_pairwise_constraints.html#fuzzyclust.semisupervised.plot_pairwise_constraints)(X[, must_link, ...]) | Overlay must-link (solid green) and cannot-link (dashed vermilion) pairs on a scatter plot. |
