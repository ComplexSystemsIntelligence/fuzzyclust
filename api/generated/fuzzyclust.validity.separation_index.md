> Separation index S: Xie–Beni in its original form, with squared memberships (Xie and Beni, 1991). Like SC but with a minimum-distance separation term. Lower is better.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.separation_index.html

# fuzzyclust.validity.separation_index

fuzzyclust.validity.separation_index(*X*, *U*, *V*, *m=2.0*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/validity.html#separation_index)

Separation index S: Xie–Beni in its original form, with squared memberships (Xie and Beni, 1991).

$$
S = \frac{\sum_{i=1}^{c}\sum_{k=1}^{N}\mu_{ik}^2\|\mathbf{x}_k-\mathbf{v}_i\|^2}
         {N\min_{i\neq j}\|\mathbf{v}_j-\mathbf{v}_i\|^2}
$$

Like SC but with a minimum-distance separation term. Lower is better.
