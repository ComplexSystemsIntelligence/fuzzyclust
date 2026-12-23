> Memberships of the entropy-regularized c-means, μ_ikproptoexp(-D^2_ik/λ). Evaluated as a softmax over the clusters after subtracting the largest logit of every sample, so that it does not underflow for small λ.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.cluster.entropy_memberships.html

# fuzzyclust.cluster.entropy_memberships

fuzzyclust.cluster.entropy_memberships(*d2*, *lam*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/cluster/fuzzifiers.html#entropy_memberships)

Memberships of the entropy-regularized c-means, $\mu_{ik}\propto\exp(-D^2_{ik}/\lambda)$.

Evaluated as a softmax over the clusters after subtracting the largest logit of every sample, so that it does not underflow for small $\lambda$.

Parameters:

**d2**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, `n_clusters`)

Squared distances.

**lam**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Regularization weight (temperature) $\lambda>0$.

## Examples using `fuzzyclust.cluster.entropy_memberships`

!

[What makes a partition fuzzy: fuzzifiers, regularization, and annealing](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_12_fuzzifiers_annealing.html)

What makes a partition fuzzy: fuzzifiers, regularization, and annealing
