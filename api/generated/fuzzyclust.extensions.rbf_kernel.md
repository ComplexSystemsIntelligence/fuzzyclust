> Gaussian (RBF) kernel matrix K_kl=exp(-γ|x_k-y_l|^2). Thin wrapper around sklearn.metrics.pairwise.rbf_kernel() with a mandatory width, kept for backward compatibility.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.rbf_kernel.html

# fuzzyclust.extensions.rbf_kernel

fuzzyclust.extensions.rbf_kernel(*X*, *Y*, *gamma*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/extensions/kernel.html#rbf_kernel)

Gaussian (RBF) kernel matrix $K_{kl}=\exp(-\gamma\|\mathbf{x}_k-\mathbf{y}_l\|^2)$.

Thin wrapper around [`sklearn.metrics.pairwise.rbf_kernel()`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.rbf_kernel.html#sklearn.metrics.pairwise.rbf_kernel) with a mandatory width, kept for backward compatibility.
