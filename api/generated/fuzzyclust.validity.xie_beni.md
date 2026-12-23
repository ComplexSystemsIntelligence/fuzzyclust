> Xie–Beni index (Xie & Beni, 1991). Total within-cluster variation over the minimal separation of prototypes. Lower is better;

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.xie_beni.html

# fuzzyclust.validity.xie_beni

fuzzyclust.validity.xie_beni(*X*, *U*, *V*, *m=2.0*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/validity.html#xie_beni)

Xie–Beni index (Xie & Beni, 1991).

$$
XB = \frac{\sum_{i=1}^{c}\sum_{k=1}^{N}\mu_{ik}^m\|\mathbf{x}_k-\mathbf{v}_i\|^2}
          {N\min_{i\neq j}\|\mathbf{v}_j-\mathbf{v}_i\|^2}
$$

Total within-cluster variation over the minimal separation of prototypes. Lower is better; the index tends to decrease monotonically for large $c$, so it is usually inspected for the first pronounced minimum.
