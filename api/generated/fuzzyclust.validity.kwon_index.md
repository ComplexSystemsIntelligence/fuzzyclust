> Kwon’s index (1998). Min is best. The Xie–Beni ratio with a punishing term in the numerator, the mean squared distance of the prototypes from the grand mean barx, which grows when prototypes are added and so removes the monotone…

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.kwon_index.html

# fuzzyclust.validity.kwon_index

fuzzyclust.validity.kwon_index(*X*, *U*, *V*, *m=2.0*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/validity.html#kwon_index)

Kwon’s index (1998). Min is best.

$$
K=\frac{\sum_{i=1}^{c}\sum_{k=1}^{N}\mu_{ik}^2\|\mathbf{x}_k-\mathbf{v}_i\|^2
         +\frac1c\sum_{i=1}^{c}\|\mathbf{v}_i-\bar{\mathbf{x}}\|^2}
        {\min_{i\neq j}\|\mathbf{v}_i-\mathbf{v}_j\|^2}
$$

The Xie–Beni ratio with a punishing term in the numerator, the mean squared distance of the prototypes from the grand mean $\bar{\mathbf{x}}$, which grows when prototypes are added and so removes the monotone decrease of XB for large $c$.
