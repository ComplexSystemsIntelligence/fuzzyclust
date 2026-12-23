> Classification (partition) entropy (Bezdek). Zero for a hard partition, log c for the fuzziest one. Lower is better.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.classification_entropy.html

# fuzzyclust.validity.classification_entropy

fuzzyclust.validity.classification_entropy(*X*, *U*, *V=None*, *m=2.0*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/validity.html#classification_entropy)

Classification (partition) entropy (Bezdek).

$$
CE = -\frac{1}{N}\sum_{i=1}^{c}\sum_{k=1}^{N}\mu_{ik}\log\mu_{ik}
$$

Zero for a hard partition, $\log c$ for the fuzziest one. Lower is better.
