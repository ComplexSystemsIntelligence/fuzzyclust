> Prototype coordinate against the chunk index for a chunked model. Draws, for every cluster, the coordinate feature of its prototype after each chunk (chunk_centers_ of SinglePassFCM or OnlineFCM);

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.plot_chunk_timeline.html

# fuzzyclust.large.plot_chunk_timeline

fuzzyclust.large.plot_chunk_timeline(*model*, *feature=0*, *ax=None*, *true_centers=None*, *weights=True*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/large/_plot.html#plot_chunk_timeline)

Prototype coordinate against the chunk index for a chunked model.

Draws, for every cluster, the coordinate `feature` of its prototype after each chunk (`chunk_centers_` of [`SinglePassFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.SinglePassFCM.html#fuzzyclust.large.SinglePassFCM) or [`OnlineFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.OnlineFCM.html#fuzzyclust.large.OnlineFCM)); the marker area is proportional to the weight the prototype carries, so a growing marker shows the single-pass prototype accumulating observations. Optional true centers per chunk are drawn as dotted lines (drifting streams).

Parameters:

**model**`fitted`[`SinglePassFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.SinglePassFCM.html#fuzzyclust.large.SinglePassFCM) or [`OnlineFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.OnlineFCM.html#fuzzyclust.large.OnlineFCM)

**feature**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=0

Which coordinate to show.

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

**true_centers**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_chunks`, `n_clusters`, `n_features`), `optional`

**weights**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

Scale the markers by `chunk_weights_`.

Returns:

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.large.plot_chunk_timeline`

!

[Fuzzy c-means for very large data: rseFCM, spFCM and oFCM](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/08_data_realities/plot_03_large_data.html)

Fuzzy c-means for very large data: rseFCM, spFCM and oFCM
