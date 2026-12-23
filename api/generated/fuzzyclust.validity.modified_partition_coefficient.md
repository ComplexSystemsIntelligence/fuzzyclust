> Modified partition coefficient (Davé, 1996). Rescales PC to [0,1] to remove its monotone trend in c. Higher is better.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.modified_partition_coefficient.html

# fuzzyclust.validity.modified_partition_coefficient

fuzzyclust.validity.modified_partition_coefficient(*X*, *U*, *V=None*, *m=2.0*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/validity.html#modified_partition_coefficient)

Modified partition coefficient (Davé, 1996).

$$
MPC = 1 - \frac{c}{c-1}\left(1 - PC\right)
$$

Rescales PC to $[0,1]$ to remove its monotone trend in $c$. Higher is better.
