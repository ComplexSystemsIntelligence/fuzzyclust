> Membership degrees μ_ik of every cluster along the sample index. Useful for time-series / ordered data where the sample order is meaningful. Abscissa (e.g. time); defaults to the sample index.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_membership_profiles.html

# fuzzyclust.plotting.plot_membership_profiles

fuzzyclust.plotting.plot_membership_profiles(*U*, *ax=None*, *x=None*, *stacked=False*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/plotting.html#plot_membership_profiles)

Membership degrees $\mu_{ik}$ of every cluster along the sample index.

Useful for time-series / ordered data where the sample order is meaningful.

Parameters:

**U**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_clusters`)

**x**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (n_samples,), `optional`

Abscissa (e.g. time); defaults to the sample index.

**stacked**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=False

Stacked area plot instead of lines.
