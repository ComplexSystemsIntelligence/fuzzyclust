> Fraction of satisfied must-link and cannot-link pairs under hard labels. Share of must-link pairs placed in the same cluster (nan if none). Share of cannot-link pairs placed in different clusters (nan if none).

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.constraint_satisfaction.html

# fuzzyclust.semisupervised.constraint_satisfaction

fuzzyclust.semisupervised.constraint_satisfaction(*labels*, *must_link=None*, *cannot_link=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/semisupervised/pcca.html#constraint_satisfaction)

Fraction of satisfied must-link and cannot-link pairs under hard `labels`.

Returns:

**must_link**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Share of must-link pairs placed in the same cluster (`nan` if none).

**cannot_link**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Share of cannot-link pairs placed in different clusters (`nan` if none).

Examples

```
>>> from fuzzyclust.semisupervised import constraint_satisfaction
>>> constraint_satisfaction([0, 0, 1, 1], must_link=[(0, 1), (1, 2)], cannot_link=[(0, 3)])
(0.5, 1.0)

```
