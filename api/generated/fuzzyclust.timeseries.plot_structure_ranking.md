> Variance–complexity trade-off VCT=σ_t n_i along the ranking of structures. Reproduces the VCT curves of Girimonte, Babuška and Abonyi: structures on the x axis in the order of increasing σ_t, their VCT on the y axis;

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.plot_structure_ranking.html

# fuzzyclust.timeseries.plot_structure_ranking

fuzzyclust.timeseries.plot_structure_ranking(*ranking*, *n_show=30*, *ax=None*, *best=None*, *label_top=5*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/timeseries/_plot.html#plot_structure_ranking)

Variance–complexity trade-off $VCT=\sigma_t n_i$ along the ranking of structures.

Reproduces the VCT curves of Girimonte, Babuška and Abonyi: structures on the x axis in the order of increasing $\sigma_t$, their VCT on the y axis; the first clear dip marks the recommended structure.

Parameters:

**ranking**[`pandas.DataFrame`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)

`ranking_` of [`MixedInputStructureSelection`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.MixedInputStructureSelection.html#fuzzyclust.timeseries.MixedInputStructureSelection).

**n_show**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=30

Number of best structures drawn.

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

**best**[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `optional`

Structure to mark (e.g. `best_structure_`).

**label_top**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=5

Annotate this many lowest-VCT structures with their inputs.

Returns:

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.timeseries.plot_structure_ranking`

!

[Model-free structure selection with mixed discrete and continuous inputs](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/04_timeseries/plot_05_mixed_input_structure.html)

Model-free structure selection with mixed discrete and continuous inputs
