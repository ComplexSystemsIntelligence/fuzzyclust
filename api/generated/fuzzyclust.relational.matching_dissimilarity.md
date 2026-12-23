> Simple matching dissimilarity δ(a,b)=Σ_j[a_j≠ b_j] between rows. Number of attributes in which the two records differ. Fuzzy k-modes on categorical survey data

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.relational.matching_dissimilarity.html

# fuzzyclust.relational.matching_dissimilarity

fuzzyclust.relational.matching_dissimilarity(*A*, *B*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/relational/kmodes.html#matching_dissimilarity)

Simple matching dissimilarity $\delta(\mathbf{a},\mathbf{b})=\sum_j[a_j\neq b_j]$ between rows.

Parameters:

**A**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_features`)

**B**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_other`, `n_features`)

Returns:

**D**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, `n_other`)

Number of attributes in which the two records differ.

Examples

```
>>> from fuzzyclust.relational import matching_dissimilarity
>>> matching_dissimilarity([["a", "x"], ["b", "x"]], [["a", "x"], ["b", "y"]])
array([[0., 2.],
       [1., 1.]])

```

## Examples using `fuzzyclust.relational.matching_dissimilarity`

!

[Fuzzy k-modes on categorical survey data](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/07_relational/plot_03_kmodes_survey.html)

Fuzzy k-modes on categorical survey data
