> Motorcycle impact data (Silverman, 1985) used throughout the MATLAB toolbox. 133 measurements of head acceleration (g) of a crash-test dummy against time after impact (ms), plus a strain-gauge index in the third column.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.datasets.load_motorcycle.html

# fuzzyclust.datasets.load_motorcycle

fuzzyclust.datasets.load_motorcycle()[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/datasets.html#load_motorcycle)

Motorcycle impact data (Silverman, 1985) used throughout the MATLAB toolbox.

133 measurements of head acceleration (g) of a crash-test dummy against time after impact (ms), plus a strain-gauge index in the third column. The time–acceleration pairs form a curved, non-uniformly dense cloud that is a classical benchmark for local models and time-aligned clustering.

Returns:

**data**[`sklearn.utils.Bunch`](https://scikit-learn.org/stable/modules/generated/sklearn.utils.Bunch.html#sklearn.utils.Bunch)

`data` (133, 2) with columns `time_ms`, `acceleration_g`; `strain` (133,), `feature_names`, `DESCR`.

References

[1]

B. W. Silverman, “Some aspects of the spline smoothing approach to non-parametric regression curve fitting”, J. R. Stat. Soc. B, 1985.

## Examples using `fuzzyclust.datasets.load_motorcycle`

!

[Feature scaling on real data: the motorcycle data set](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_07_motorcycle_scaling.html)

Feature scaling on real data: the motorcycle data set
