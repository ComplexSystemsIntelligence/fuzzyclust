> A ring has no interior points, so a point prototype placed at its center is far from every member, and FCM cannot tell concentric rings apart at all.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/06_extensions/plot_06_fuzzy_c_shells.html

# Fuzzy c-shells: circles as prototypes

A ring has no interior points, so a point prototype placed at its center is far from every member, and FCM cannot tell concentric rings apart at all. Shell clustering describes cluster $i$ by a center $\mathbf{v}_i$*and* a radius $r_i$ and measures the distance of a sample as its deviation from the circle. The fuzzy c-spherical shells algorithm (FCSS) of Krishnapuram, Nasraoui and Frigui uses the *algebraic* distance $(\|\mathbf{x}_k-\mathbf{v}_i\|^2-r_i^2)^2$, which is quadratic in a reparametrized prototype and therefore has a closed-form weighted least-squares update; Davé’s original fuzzy c-shells (FCS) uses the *radial* distance $(\|\mathbf{x}_k-\mathbf{v}_i\|-r_i)^2$ and needs a Newton iteration per cluster. The example recovers the radii of concentric and of intersecting circles, compares the two algorithms, and shows why the initialization matters.

```Python
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import [linear_sum_assignment](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html#scipy.optimize.linear_sum_assignment)
from sklearn.metrics import [adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)

from fuzzyclust import FCM
from fuzzyclust.datasets import [make_rings](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.datasets.make_rings.html#fuzzyclust.datasets.make_rings)
from fuzzyclust.extensions import [FuzzyCShells](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.FuzzyCShells.html#fuzzyclust.extensions.FuzzyCShells), [make_circles](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.make_circles.html#fuzzyclust.extensions.make_circles), [plot_shells](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.plot_shells.html#fuzzyclust.extensions.plot_shells)
from fuzzyclust.plotting import [PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE), [plot_membership_contours](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_membership_contours.html#fuzzyclust.plotting.plot_membership_contours)

Xr, yr = [make_rings](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.datasets.make_rings.html#fuzzyclust.datasets.make_rings)(n_samples_per_ring=150, radii=(1.0, 3.0), noise=0.1, random_state=0)
Xc, yc = [make_circles](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.make_circles.html#fuzzyclust.extensions.make_circles)(centers=((0.0, 0.0), (3.0, 1.0), (1.0, 3.5)), radii=(2.0, 1.2, 1.0),
                      n_samples_per_circle=120, noise=0.06, random_state=0)
true_c = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([[0.0, 0.0], [3.0, 1.0], [1.0, 3.5]])
true_r = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([2.0, 1.2, 1.0])

def match(model, centers, radii):
    """Center and radius errors after matching the shells to the true circles."""
    D = [np.linalg.norm](https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html#numpy.linalg.norm)(model.cluster_centers_[:, None] - centers[None], axis=2)
    r, c = [linear_sum_assignment](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html#scipy.optimize.linear_sum_assignment)(D)
    return D[r, c].max(), np.abs(model.radii_[r] - radii[c]).max()

```

## Concentric rings and intersecting circles

FCM halves the rings and finds nothing on the intersecting circles either. FCSS recovers the radii 1 and 3 of the rings to two decimals, and on three circles that intersect and partly cover each other it finds the centers and radii to within a few hundredths; points near an intersection share their membership. The concentric rings need several restarts (see the parameter study), whereas on the intersecting circles the hardened FCM start is already good enough.

```Python
# [snippet:fit]
fcm_r = FCM(n_clusters=2, random_state=0).fit(Xr)
fcss_r = [FuzzyCShells](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.FuzzyCShells.html#fuzzyclust.extensions.FuzzyCShells)(n_clusters=2, algorithm="fcss", n_init=5, random_state=0).fit(Xr)
fcss_c = [FuzzyCShells](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.FuzzyCShells.html#fuzzyclust.extensions.FuzzyCShells)(n_clusters=3, algorithm="fcss", random_state=0).fit(Xc)
print(f"rings: FCM ARI = {[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(yr, fcm_r.labels_):.2f}, FCSS ARI = "
      f"{[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(yr, fcss_r.labels_):.2f}, radii found {[np.sort](https://numpy.org/doc/stable/reference/generated/numpy.sort.html#numpy.sort)(fcss_r.radii_).round(2)} (true 1, 3)")
ce, re = match(fcss_c, true_c, true_r)
print(f"circles: FCSS ARI = {[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(yc, fcss_c.labels_):.2f}, "
      f"largest center error {ce:.3f}, largest radius error {re:.3f}")
# [/snippet:fit]

fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 3, figsize=(15, 4.6))
[plot_membership_contours](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_membership_contours.html#fuzzyclust.plotting.plot_membership_contours)(fcm_r, Xr, ax=axes[0], labels=False)
axes[0].set_aspect("equal")
axes[0].set_title(f"FCM on two rings: ARI = {[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(yr, fcm_r.labels_):.2f}")
[plot_shells](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.plot_shells.html#fuzzyclust.extensions.plot_shells)(Xr, fcss_r, ax=axes[1])
axes[1].set_title(f"FCSS on two rings: radii {[np.sort](https://numpy.org/doc/stable/reference/generated/numpy.sort.html#numpy.sort)(fcss_r.radii_).round(2)}")
[plot_shells](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.plot_shells.html#fuzzyclust.extensions.plot_shells)(Xc, fcss_c, ax=axes[2])
axes[2].set_title(f"FCSS on three intersecting circles: ARI = {[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(yc, fcss_c.labels_):.2f}")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

![FCM on two rings: ARI = -0.00, FCSS on two rings: radii [1. 3.], FCSS on three intersecting circles: ARI = 0.97](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_06_fuzzy_c_shells_001.png)

```
rings: FCM ARI = -0.00, FCSS ARI = 1.00, radii found [1. 3.] (true 1, 3)
circles: FCSS ARI = 0.97, largest center error 0.015, largest radius error 0.007

```

The membership of a point in a shell depends only on its radial deviation from the circle, so the contours of the maximal membership are rings around the fitted circles, and the membership drops toward the center of a circle as well as away from it.

```Python
fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 2, figsize=(11, 4.8))
[plot_membership_contours](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_membership_contours.html#fuzzyclust.plotting.plot_membership_contours)(fcss_r, Xr, ax=axes[0], labels=False)
for i, (v, r) in enumerate(zip(fcss_r.cluster_centers_, fcss_r.radii_, strict=True)):
    axes[0].add_patch(plt.Circle(v, r, fill=False, lw=2, color=[PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[i]))
axes[0].set_aspect("equal")
axes[0].set_title("FCSS: maximal membership around the two rings")
E = fcss_c.radial_deviation(Xc)
own = E[[np.arange](https://numpy.org/doc/stable/reference/generated/numpy.arange.html#numpy.arange)(len(Xc)), fcss_c.labels_]
for i in range(3):
    axes[1].hist(own[fcss_c.labels_ == i], bins=25, color=[PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[i], alpha=0.7, label=f"shell {i + 1}")
axes[1].set_xlabel(r"signed radial deviation $\|\mathbf{x}_k-\mathbf{v}_i\|-r_i$ from the own shell")
axes[1].set_ylabel("samples")
axes[1].set_title("Radial residuals of the intersecting circles (noise 0.06)")
axes[1].legend(frameon=False, fontsize=8)
axes[1].grid(True, color="0.9")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

![FCSS: maximal membership around the two rings, Radial residuals of the intersecting circles (noise 0.06)](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_06_fuzzy_c_shells_002.png)

## Parameter study I: initialization and restarts

Shell clustering has a notorious local minimum: one big circle through everything, with the other shells fitting noise. The default start, the hardened FCM partition, works well when the shells are separate or intersect (the FCM groups then lie on different circles), but on *concentric* rings FCM halves every ring and both shells converge to the mean radius. Random restarts (`n_init`) escape this trap because the best run by the objective is kept: with ten restarts the rings are found from every seed. On concentric rings, random point prototypes need fewer restarts than the FCM start, which spends its first run on the halved rings.

```Python
fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 3, figsize=(15, 4.6))
for ax, n_init in zip(axes[:2], (1, 5), strict=True):
    model = [FuzzyCShells](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.FuzzyCShells.html#fuzzyclust.extensions.FuzzyCShells)(n_clusters=2, n_init=n_init, random_state=0).fit(Xr)
    [plot_shells](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.plot_shells.html#fuzzyclust.extensions.plot_shells)(Xr, model, ax=ax)
    ax.set_title(f"rings, init='fcm', n_init = {n_init}: radii {[np.sort](https://numpy.org/doc/stable/reference/generated/numpy.sort.html#numpy.sort)(model.radii_).round(2)}, J = {model.objective_:.1f}")
seeds = range(10)
n_inits = (1, 3, 5, 10)
for j, (init, color) in enumerate((("fcm", [PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[0]), ("random", [PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[1]), ("kmeans++", [PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[2]))):
    means, lows, highs = , , 
    for n_init in n_inits:
        aris = [[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(yr, [FuzzyCShells](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.FuzzyCShells.html#fuzzyclust.extensions.FuzzyCShells)(n_clusters=2, init=init, n_init=n_init, random_state=s).fit(Xr).labels_)
                for s in seeds]
        means.append([np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)(aris))
        lows.append([np.min](https://numpy.org/doc/stable/reference/generated/numpy.min.html#numpy.min)(aris))
        highs.append([np.max](https://numpy.org/doc/stable/reference/generated/numpy.max.html#numpy.max)(aris))
    pos = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)(n_inits) * (1.0 + 0.08 * (j - 1))  # small horizontal offset per initialization
    axes[2].errorbar(pos, means, yerr=[[np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)(means) - lows, [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)(highs) - means], fmt="o-", color=color,
                     capsize=3, lw=1.2, label=f"init = '{init}'")
    print(f"rings, init = '{init}': mean ARI over 10 seeds for n_init = {n_inits}: {[np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)(means, 2)}")
axes[2].set_xscale("log")
axes[2].set_xticks(n_inits, [str(n) for n in n_inits])
axes[2].set_xlabel("number of restarts n_init")
axes[2].set_ylabel("adjusted Rand index (mean and range over 10 seeds)")
axes[2].set_title("Rings: how often the two shells are found")
axes[2].legend(frameon=False, fontsize=8)
axes[2].grid(True, color="0.9")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()
print("intersecting circles, n_init = 1: ARI with init='fcm' "
      f"{[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(yc, [FuzzyCShells](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.FuzzyCShells.html#fuzzyclust.extensions.FuzzyCShells)(n_clusters=3, init='fcm', random_state=0).fit(Xc).labels_):.2f}, "
      f"init='random' {[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(yc, [FuzzyCShells](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.FuzzyCShells.html#fuzzyclust.extensions.FuzzyCShells)(n_clusters=3, init='random', random_state=0).fit(Xc).labels_):.2f}")

```

![rings, init='fcm', n_init = 1: radii [2.11 2.23], J = 746.0, rings, init='fcm', n_init = 5: radii [1. 3.], J = 62.3, Rings: how often the two shells are found](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_06_fuzzy_c_shells_003.png)

```
rings, init = 'fcm': mean ARI over 10 seeds for n_init = (1, 3, 5, 10): [0.  0.9 0.9 1. ]
rings, init = 'random': mean ARI over 10 seeds for n_init = (1, 3, 5, 10): [0.5 1.  1.  1. ]
rings, init = 'kmeans++': mean ARI over 10 seeds for n_init = (1, 3, 5, 10): [0.5 0.9 1.  1. ]
intersecting circles, n_init = 1: ARI with init='fcm' 0.97, init='random' 0.08

```

## Parameter study II: FCSS versus FCS, and the exponent $m$

Near a shell the algebraic distance is about $2r_i$ times the radial one, so FCSS weights the same deviation more on a large shell than on a small one, and its memberships favor small shells. On well-separated shells both algorithms give the same answer; with three concentric rings of radii 1, 1.6 and 3 the bias shows: FCS separates the two inner rings more reliably, at the price of the Newton steps. The exponent $m$ plays its usual role and hardly changes the difference between FCSS and FCS.

```Python
X3, y3 = [make_rings](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.datasets.make_rings.html#fuzzyclust.datasets.make_rings)(n_samples_per_ring=120, radii=(1.0, 1.6, 3.0), noise=0.06, random_state=0)
fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 2, figsize=(11, 4.8))
for ax, algorithm in zip(axes, ("fcss", "fcs"), strict=True):
    model = [FuzzyCShells](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.FuzzyCShells.html#fuzzyclust.extensions.FuzzyCShells)(n_clusters=3, algorithm=algorithm, n_init=10, random_state=0).fit(X3)
    [plot_shells](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.plot_shells.html#fuzzyclust.extensions.plot_shells)(X3, model, ax=ax)
    ax.set_title(f"{algorithm.upper()} on three rings: radii {[np.sort](https://numpy.org/doc/stable/reference/generated/numpy.sort.html#numpy.sort)(model.radii_).round(2)}, "
                 f"ARI = {[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(y3, model.labels_):.2f}")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()
print("three concentric rings, ARI (mean over 5 seeds, n_init = 10):")
for algorithm in ("fcss", "fcs"):
    aris = [[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(y3, [FuzzyCShells](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.FuzzyCShells.html#fuzzyclust.extensions.FuzzyCShells)(n_clusters=3, algorithm=algorithm, n_init=10, random_state=s).fit(X3).labels_)
            for s in range(5)]
    print(f"  {algorithm}: {[np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)(aris):.2f} (min {[np.min](https://numpy.org/doc/stable/reference/generated/numpy.min.html#numpy.min)(aris):.2f})")
print("intersecting circles: center / radius error and memberships against m")
for m in (1.3, 2.0, 3.0):
    for algorithm in ("fcss", "fcs"):
        model = [FuzzyCShells](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.FuzzyCShells.html#fuzzyclust.extensions.FuzzyCShells)(n_clusters=3, m=m, algorithm=algorithm, random_state=0).fit(Xc)
        ce, re = match(model, true_c, true_r)
        print(f"  m = {m}, {algorithm}: center error {ce:.3f}, radius error {re:.3f}, "
              f"mean max membership {model.membership_.max(axis=1).mean():.2f}")

```

![FCSS on three rings: radii [1.01 1.59 2.99], ARI = 1.00, FCS on three rings: radii [1.   1.59 2.99], ARI = 1.00](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_06_fuzzy_c_shells_004.png)

```
three concentric rings, ARI (mean over 5 seeds, n_init = 10):
  fcss: 0.80 (min 0.50)
  fcs: 0.90 (min 0.50)
intersecting circles: center / radius error and memberships against m
  m = 1.3, fcss: center error 0.015, radius error 0.007, mean max membership 1.00
  m = 1.3, fcs: center error 0.016, radius error 0.010, mean max membership 1.00
  m = 2.0, fcss: center error 0.015, radius error 0.007, mean max membership 0.99
  m = 2.0, fcs: center error 0.016, radius error 0.009, mean max membership 0.98
  m = 3.0, fcss: center error 0.014, radius error 0.007, mean max membership 0.95
  m = 3.0, fcs: center error 0.016, radius error 0.008, mean max membership 0.93

```

**Take-away.** Replacing the point prototype by a center and a radius lets the c-means functional describe hollow clusters; the membership formula is unchanged and depends on the radial deviation from the shell. FCSS with the algebraic distance has a closed-form update and is the default; FCS with the radial distance is unbiased with respect to the shell size and worth its Newton steps when nested shells of similar radius must be separated. Start from the hardened FCM partition for separate or intersecting shells, and use restarts for concentric ones.

**Total running time of the script:** (0 minutes 12.710 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
