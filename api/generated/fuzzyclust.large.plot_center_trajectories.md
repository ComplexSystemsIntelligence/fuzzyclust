> Trajectories of the prototypes over the chunks on top of (a subsample of) the 2-D data. At most this many samples are drawn (random subsample).

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.plot_center_trajectories.html

# fuzzyclust.large.plot_center_trajectories

fuzzyclust.large.plot_center_trajectories(*X*, *model*, *ax=None*, *max_points=4000*, *random_state=0*, *labels=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/large/_plot.html#plot_center_trajectories)

Trajectories of the prototypes over the chunks on top of (a subsample of) the 2-D data.

Parameters:

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, 2)

**model**`fitted`[`SinglePassFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.SinglePassFCM.html#fuzzyclust.large.SinglePassFCM) or [`OnlineFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.OnlineFCM.html#fuzzyclust.large.OnlineFCM)

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

**max_points**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=4000

At most this many samples are drawn (random subsample).

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=0

**labels**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (n_samples,), `optional`

Hard labels for coloring the samples (default: `model.labels_` when it covers `X`, otherwise gray).

Returns:

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`
