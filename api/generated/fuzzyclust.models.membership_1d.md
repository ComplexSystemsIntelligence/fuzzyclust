> Evaluate the fuzzy sets of one feature at the values x. The sets are parameterized by a center v and a width σ (the parameters of a Gaussian cluster); the shapes are

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.membership_1d.html

# fuzzyclust.models.membership_1d

fuzzyclust.models.membership_1d(*x*, *centers*, *sigmas*, *shape='trapezoid'*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/models/partition.html#membership_1d)

Evaluate the fuzzy sets of one feature at the values `x`.

The sets are parameterized by a center $v$ and a width $\sigma$ (the parameters of a Gaussian cluster); the shapes are

- `"gaussian"`: $A(x)=\exp(-\tfrac12 (x-v)^2/\sigma^2)$;

- `"trapezoid"`: the trapezoid with corner points $a=v-3\sigma,\ b=v-0.5\sigma,\ c=v+0.5\sigma,\ d=v+3\sigma$ (Abonyi 2010);

- `"triangle"`: the triangle with corners $v-3\sigma,\ v,\ v+3\sigma$.

Returns:

**A**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` ([`len`](https://docs.python.org/3/builtins/functions.html#len)(`x`), `n_sets`)
