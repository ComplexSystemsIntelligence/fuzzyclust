"""The partition must not depend on the unit in which the data are measured."""

import warnings

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from fuzzyclust import FCM, GG, GK, validity
from fuzzyclust.cluster import KMeans, KMedoids, PolynomialFuzzifierFCM, RegularizedFCM
from fuzzyclust.collaborative import CollaborativeFCM
from fuzzyclust.datasets import load_breast_cancer, make_ellipses
from fuzzyclust.extensions import (
    PCM,
    PFCM,
    SCAD,
    FeatureWeightedFCM,
    FuzzyCShells,
    FuzzyCVarieties,
    NoiseClustering,
    VolumePrototypeFCM,
)
from fuzzyclust.graph import minimum_spanning_tree
from fuzzyclust.models import (
    FuzzyCRegression,
    ModifiedGG,
    SupervisedFuzzyClassifier,
    TakagiSugeno,
    weighted_least_squares,
)
from fuzzyclust.semisupervised import PairwiseConstrainedFCM, SemiSupervisedFCM
from fuzzyclust.timeseries import ChaoticPredictor, FuzzySegmentation
from fuzzyclust.viz import Sammon

FACTORS = [1e-4, 1e4]
X3, Y3 = make_ellipses(random_state=0)
U0 = FCM(3, random_state=0).fit(X3).membership_
V0 = FCM(3, random_state=0).fit(X3).cluster_centers_

# estimator built for data multiplied by f; hyperparameters with a unit are rescaled
UNSUPERVISED = {
    "FCM": lambda f: FCM(3, init=U0),
    "GK": lambda f: GK(3, init=U0),
    "GK-gamma": lambda f: GK(3, init=U0, gamma=0.1),
    "GG": lambda f: GG(3, init=U0),
    "GG-gamma": lambda f: GG(3, init=U0, gamma=0.1),
    "Noise": lambda f: NoiseClustering(3, init=U0),
    "Noise-delta": lambda f: NoiseClustering(3, init=U0, delta=0.5 * f),
    "PCM": lambda f: PCM(3, init=f * V0),
    "PFCM": lambda f: PFCM(3, init=f * V0),
    "Volume": lambda f: VolumePrototypeFCM(3, init=U0),
    "Volume-adaptive": lambda f: VolumePrototypeFCM(3, init=U0, norm="adaptive"),
    "SCAD1": lambda f: SCAD(3, init=U0, variant="scad1"),
    "SCAD2": lambda f: SCAD(3, init=U0, variant="scad2"),
    "FeatureWeighted": lambda f: FeatureWeightedFCM(3, init=U0),
    "Varieties": lambda f: FuzzyCVarieties(3, init=U0),
    "Polynomial": lambda f: PolynomialFuzzifierFCM(3, init=U0),
    "Regularized": lambda f: RegularizedFCM(3, init=U0, lam=f**2),
}


def _same(a, b, tol=1e-6):
    assert np.abs(np.asarray(a) - np.asarray(b)).max() < tol


@pytest.mark.parametrize("name", sorted(UNSUPERVISED))
@pytest.mark.parametrize("f", FACTORS)
def test_partition_is_scale_invariant(name, f):
    make = UNSUPERVISED[name]
    a, b = make(1.0).fit(X3), make(f).fit(f * X3)
    _same(a.membership_, b.membership_)
    far = np.vstack([X3, 50 * X3])
    _same(a.predict_proba(far), b.predict_proba(f * far))


@pytest.mark.parametrize("f", FACTORS)
def test_shells(f):
    from fuzzyclust.extensions import make_circles

    X = make_circles(random_state=0)[0]
    a, b = (FuzzyCShells(2, random_state=0).fit(g * X) for g in (1.0, f))
    _same(a.membership_, b.membership_)


@pytest.mark.parametrize("f", FACTORS)
def test_semisupervised_and_collaborative(f):
    y = np.full(len(X3), -1)
    y[::10] = Y3[::10]
    a, b = (SemiSupervisedFCM(3, random_state=0).fit(g * X3, y).membership_ for g in (1.0, f))
    _same(a, b)
    a, b = (PairwiseConstrainedFCM(3, random_state=0).fit(g * X3).membership_ for g in (1.0, f))
    _same(a, b)
    must = [(0, 1), (2, 3)]
    a, b = (PairwiseConstrainedFCM(3, random_state=0, alpha="auto").fit(g * X3, must_link=must).membership_
            for g in (1.0, f))
    _same(a, b)
    a, b = (CollaborativeFCM(3, random_state=0).fit([g * X3, g * X3[:, ::-1]]) for g in (1.0, f))
    _same(a.memberships_[0], b.memberships_[0])


def _regression_data():
    r = np.random.default_rng(0)
    x = np.sort(r.uniform(-3, 3, (300, 1)), axis=0)
    return x, np.where(x[:, 0] < 0, x[:, 0], 3 - 2 * x[:, 0]) + 0.05 * r.normal(size=300)


@pytest.mark.parametrize("f", FACTORS)
@pytest.mark.parametrize("g", FACTORS)
def test_models_with_an_output(f, g):
    x, y = _regression_data()
    a = ModifiedGG(3, random_state=0).fit(x, y)
    b = ModifiedGG(3, random_state=0).fit(f * x, g * y)
    _same(a.membership_, b.membership_)
    _same(a.predict(x), b.predict(f * x) / g, 1e-5)
    # a remote input: the nearest rule in the log-distance, not an even split
    P = a.predict_proba([[1000.0]])
    assert P.max() > 0.99
    _same(P, b.predict_proba([[1000.0 * f]]))
    for kw in ({}, {"antecedent": "gg_projected"}, {"antecedent": "gk_projected"}, {"consequent": "global"}):
        a, b = (TakagiSugeno(3, random_state=0, **kw).fit(p * x, q * y) for p, q in ((1.0, 1.0), (f, f)))
        _same(a.predict(x), b.predict(f * x) / f, 1e-4)
    a, b = (FuzzyCRegression(2, random_state=0).fit(p * x, q * y) for p, q in ((1.0, 1.0), (f, g)))
    _same(a.membership_, b.membership_, 1e-4)


@pytest.mark.parametrize("f", FACTORS)
def test_supervised_classifier(f):
    a, b = (SupervisedFuzzyClassifier(3, random_state=0).fit(g * X3, Y3) for g in (1.0, f))
    _same(a.predict_proba(X3), b.predict_proba(f * X3))
    _same(a.cluster_membership(100 * X3, Y3), b.cluster_membership(100 * f * X3, Y3))


@pytest.mark.parametrize("f", FACTORS)
def test_time_series(f):
    r = np.random.default_rng(1)
    y = np.empty(500)
    y[0] = 0.3
    for k in range(499):
        y[k + 1] = 3.8 * y[k] * (1 - y[k])
    y += 0.02 * r.normal(size=500)
    a, b = (ChaoticPredictor(n_clusters=4, dim=2, random_state=0).fit(g * y) for g in (1.0, f))
    _same(a.membership_, b.membership_)
    X = np.vstack([r.normal(0, [1, 0.1, 0.1], (100, 3)), r.normal(1, [0.1, 1, 0.1], (100, 3))])
    for distance in ("ppca", "q", "t2"):
        a, b = (FuzzySegmentation(2, n_components=1, distance=distance).fit(g * X).membership_
                for g in (1.0, f))
        _same(a, b)


@pytest.mark.parametrize("cls", [GK, GG])
def test_many_correlated_variables(cls):
    # det(F) is about 1e-34 (GK) and 1e-46 (GG) here
    X = StandardScaler().fit_transform(load_breast_cancer().data)
    init = FCM(2, init="kmeans++", n_init=10, random_state=0).fit(X).membership_
    a, b = (cls(2, init=init, tol=1e-6, max_iter=1000).fit(g * X).membership_ for g in (1, 6))
    _same(a, b)


def test_shrinkage_does_not_vanish_with_many_variables():
    # det(F0) underflows to zero for 200 variables with standard deviation 0.01
    from fuzzyclust._utils import regularize_covariance

    F0 = 1e-4 * np.eye(200)
    F = regularize_covariance(np.zeros((200, 200)) + np.diag(np.r_[1e-4, np.zeros(199)]), F0, gamma=0.5)
    assert np.diag(F)[1] == pytest.approx(0.5e-4)


def test_singular_covariance_is_treated_alike_in_every_unit():
    t = np.random.default_rng(0).normal(size=200)
    X = np.column_stack([t + 5 * (np.arange(200) % 2), 2 * t])
    X = np.column_stack([X, X.sum(axis=1)])  # an exactly dependent column
    init = FCM(2, random_state=0).fit(X).membership_
    for cls in (GK, GG):
        a, b = (cls(2, init=init).fit(g * X).membership_ for g in (1.0, 1024.0))
        _same(a, b, 1e-3)


def test_gg_far_sample_is_not_split_evenly():
    X = np.random.default_rng(0).normal(size=(200, 2))
    X[:100] *= 0.3
    U = GG(2, random_state=0).fit(X).predict_proba([[80.0, 0.0]])
    assert U.max() > 0.99


@pytest.mark.parametrize("f", FACTORS)
def test_validity_indices(f):
    n = X3.shape[1]
    index = {"partition_index": 0, "separation_index": 0, "xie_beni": 0, "kwon_index": 0, "pcaes_index": 0,
             "pbmf_index": 2, "average_partition_density": -n, "partition_density": -n,
             "fuzzy_hypervolume": n}
    for name, power in index.items():
        fun = getattr(validity, name)
        assert fun(f * X3, U0, f * V0) / f**power == pytest.approx(fun(X3, U0, V0), rel=1e-6), name


@pytest.mark.parametrize("f", FACTORS)
def test_least_squares_mst_and_sammon(f):
    r = np.random.default_rng(0)
    Xe = np.column_stack([r.normal(size=50), np.ones(50)])
    Y = Xe @ np.array([[2.0], [1.0]])
    th = weighted_least_squares(Xe * [f, 1.0], Y, np.ones(50))
    np.testing.assert_allclose(th[:, 0] * [f, 1.0], [2.0, 1.0], rtol=1e-8)
    X = np.vstack([X3[:40], X3[:3]])  # with duplicates
    (_e1, w1), (_e2, w2) = minimum_spanning_tree(X), minimum_spanning_tree(f * X)
    np.testing.assert_allclose(w1, w2 / f, atol=1e-8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a, b = (Sammon(random_state=0, max_iter=50).fit(g * load_breast_cancer().data[:60, :5])
                for g in (1.0, f))
    assert a.stress_ == pytest.approx(b.stress_, rel=1e-3)


@pytest.mark.parametrize("cls", [KMeans, KMedoids])
def test_refit_does_not_use_the_previous_prototypes(cls):
    init = 100.0 + np.arange(12.0).reshape(6, 2)  # most initial clusters are empty
    est = cls(3, init=V0).fit(X3)
    est.set_params(n_clusters=6, init=init).fit(X3)
    _same(est.cluster_centers_, cls(6, init=init).fit(X3).cluster_centers_)
