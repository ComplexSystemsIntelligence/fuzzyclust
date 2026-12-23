> Validate a (square or rectangular) dissimilarity matrix. Required number of columns (the training objects). Require a symmetric square matrix with a zero diagonal and non-negative entries.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.relational.check_dissimilarity_matrix.html

# fuzzyclust.relational.check_dissimilarity_matrix

fuzzyclust.relational.check_dissimilarity_matrix(*R*, *n_objects=None*, *square=True*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/relational/dissimilarity.html#check_dissimilarity_matrix)

Validate a (square or rectangular) dissimilarity matrix.

Parameters:

**R**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_samples`) `or` (`n_samples`, `n_objects`)

**n_objects**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Required number of columns (the training objects).

**square**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

Require a symmetric square matrix with a zero diagonal and non-negative entries.

Returns:

**R**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of`[`float`](https://docs.python.org/3/builtins/functions.html#float)
