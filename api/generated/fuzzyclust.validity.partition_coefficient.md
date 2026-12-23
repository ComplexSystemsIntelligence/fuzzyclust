> Partition coefficient (Bezdek). Measures the amount of overlap between clusters; PC=1 for a hard partition and 1/c for the fuzziest one. Higher is better.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.partition_coefficient.html

# fuzzyclust.validity.partition_coefficient

fuzzyclust.validity.partition_coefficient(*X*, *U*, *V=None*, *m=2.0*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/validity.html#partition_coefficient)

Partition coefficient (Bezdek).

$$
PC = \frac{1}{N}\sum_{i=1}^{c}\sum_{k=1}^{N}\mu_{ik}^2
$$

Measures the amount of overlap between clusters; $PC=1$ for a hard partition and $1/c$ for the fuzziest one. Higher is better. Its drawback is the monotone dependence on $c$ and the lack of a direct connection to the data.
