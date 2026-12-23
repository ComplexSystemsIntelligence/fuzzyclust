> Memberships of the quadratically regularized c-means (Miyamoto & Umayahara). Minimizes Σ_iμ_i D^2_i+λΣ_iμ_i^2 over the simplex. For the set A_k of clusters with positive membership,

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.cluster.quadratic_memberships.html

# fuzzyclust.cluster.quadratic_memberships

fuzzyclust.cluster.quadratic_memberships(*d2*, *lam*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/cluster/fuzzifiers.html#quadratic_memberships)

Memberships of the quadratically regularized c-means (Miyamoto & Umayahara).

Minimizes $\sum_i\mu_i D^2_i+\lambda\sum_i\mu_i^2$ over the simplex. For the set $A_k$ of clusters with positive membership,

$$
\mu_{ik}=\frac{1}{|A_k|}\Bigl(1+\frac{1}{2\lambda}\sum_{j\in A_k}(D^2_{jk}-D^2_{ik})\Bigr),
$$

and $\mu_{ik}=0$ otherwise; $A_k$ consists of the $\hat c_k$ nearest prototypes, where $\hat c_k$ is the largest number for which the formula is positive. This is the Euclidean projection of $-\mathbf{D}^2_{\cdot k}/(2\lambda)$ onto the simplex.

Parameters:

**d2**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, `n_clusters`)

**lam**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Regularization weight $\lambda>0$.

## Examples using `fuzzyclust.cluster.quadratic_memberships`

!

[What makes a partition fuzzy: fuzzifiers, regularization, and annealing](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_12_fuzzifiers_annealing.html)

What makes a partition fuzzy: fuzzifiers, regularization, and annealing
