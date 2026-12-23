> Rescale an FCM-type partition obtained with exponent m to the one exponent m_ref would give.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.cluster.reference_fuzziness.html

# fuzzyclust.cluster.reference_fuzziness

fuzzyclust.cluster.reference_fuzziness(*U*, *m*, *m_ref=2.0*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/cluster/merging.html#reference_fuzziness)

Rescale an FCM-type partition obtained with exponent `m` to the one exponent `m_ref` would give.

For memberships of the form $\mu_{ik}\propto(D^2_{ik})^{-1/(m-1)}$ the partition for another exponent follows from the same distances by $\mu'_{ik}\propto\mu_{ik}^{(m-1)/(m_{\mathrm{ref}}-1)}$; a hard partition (`m<=1`) is returned unchanged.

## Examples using `fuzzyclust.cluster.reference_fuzziness`

!

[Three routes to the number of clusters: merging, validity scan, and stability](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_14_merging_stability.html)

Three routes to the number of clusters: merging, validity scan, and stability
