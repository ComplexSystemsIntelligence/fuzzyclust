> Agreement between the sites as a function of the collaboration weight α. Pairs of sites to draw; default all pairs.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.collaborative.plot_collaboration_trajectory.html

# fuzzyclust.collaborative.plot_collaboration_trajectory

fuzzyclust.collaborative.plot_collaboration_trajectory(*alphas*, *models*, *ax=None*, *site_pairs=None*, *metric='fuzzy_rand'*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/collaborative/_plot.html#plot_collaboration_trajectory)

Agreement between the sites as a function of the collaboration weight $\alpha$.

Parameters:

**alphas**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`float`](https://docs.python.org/3/builtins/functions.html#float)

**models**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of``fitted`[`CollaborativeFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.collaborative.CollaborativeFCM.html#fuzzyclust.collaborative.CollaborativeFCM)

One per value of `alphas`.

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

**site_pairs**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of` ([`int`](https://docs.python.org/3/builtins/functions.html#int), [`int`](https://docs.python.org/3/builtins/functions.html#int)), `optional`

Pairs of sites to draw; default all pairs.

**metric**{“fuzzy_rand”, “distance”}, default=”fuzzy_rand”

Fuzzy Rand index between the site partitions (`site_agreement`) or the squared partition distance (`partition_distances_`).

Returns:

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.collaborative.plot_collaboration_trajectory`

!

[Collaborative fuzzy clustering across three data sites](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_04_collaborative_sites.html)

Collaborative fuzzy clustering across three data sites
