:description: Which Python package for fuzzy clustering? A comparison of fuzzyclust, scikit-fuzzy, fuzzy-c-means, scikit-cmeans and SCPP, and answers to frequent questions on FCM, Gustafson–Kessel, Gath–Geva and cluster validity in Python.

Fuzzy clustering in Python: choosing a package
==============================================

Several Python packages implement fuzzy clustering, and they differ mainly in
scope. This page compares them as of December 2026 so that you can pick the
one that fits your problem, including the cases where another package is the
better choice. The comparison is limited to what each project documents
publicly; corrections are welcome as an issue on
`GitHub <https://github.com/ComplexSystemsIntelligence/fuzzyclust/issues>`__.

In short
--------

* If you need **fuzzy c-means only**, a small dependency such as
  ``scikit-fuzzy`` or ``fuzzy-c-means`` is enough.
* If you need **clusters of different shape, size or density**
  (Gustafson–Kessel, Gath–Geva) with **cluster validity indices**, both
  ``fuzzyclust`` and ``fuzzy-c-means`` (from version 2) provide them. For the
  methods built on fuzzy clusters (Takagi–Sugeno model identification,
  time-series segmentation, fuzzy Sammon mapping), use ``fuzzyclust``.
* If you are moving code from the MATLAB *Fuzzy Clustering and Data Analysis
  Toolbox*, ``fuzzyclust`` is its Python successor; :doc:`migration` maps
  every MATLAB function to its estimator.
* If you need **evidential, rough-set or deep soft clustering**, look at SCPP
  or ``evclust``, which cover those families.

Comparison
----------

.. list-table::
   :header-rows: 1
   :widths: 18 30 9 9 10 12 12

   * - Package
     - Scope
     - GK
     - GG
     - Validity indices
     - Models built on clusters
     - scikit-learn API
   * - **fuzzyclust**
     - Hard, fuzzy, possibilistic, noise, kernel, shape-prototype, graph-based,
       relational, incomplete-data, streaming and image clustering;
       co-clustering, collaborative clustering and ensembles
     - yes
     - yes
     - 16 indices, scans over *c*, fuzzy Rand indices
     - Takagi–Sugeno, fuzzy c-regression, fuzzy classifiers, segmentation
     - yes
   * - `scikit-fuzzy <https://github.com/scikit-fuzzy/scikit-fuzzy>`__
     - Fuzzy logic toolkit; clustering module with fuzzy c-means and
       prediction for new data
     - no
     - no
     - fuzzy partition coefficient
     - fuzzy inference (separate module)
     - no
   * - `fuzzy-c-means <https://pypi.org/project/fuzzy-c-means/>`__
     - Fuzzy c-means, possibilistic and fuzzy-possibilistic, kernel and
       medoid variants (version 2.3.1)
     - yes
     - yes
     - yes (``validation`` module)
     - no
     - partly
   * - `scikit-cmeans <https://bm424.github.io/scikit-cmeans/>`__
     - Hard, probabilistic and possibilistic c-means
     - plugin
     - no
     - no
     - no
     - loosely
   * - `SCPP <https://soft-clustering.readthedocs.io/>`__
     - 42 soft clustering algorithms: fuzzy, possibilistic, evidential,
       probabilistic, rough-set, kernel, graph, ensemble and deep methods
     - yes
     - not documented
     - yes
     - no
     - see project

What sets fuzzyclust apart is not the number of algorithms but their
coherence: every estimator is an instance of one alternating-optimization
template, uses the notation of the open-access book
`Fuzzy Clustering and Data Analysis in Python <book/index.html>`__, and lists
the original publication of its method in the docstring.

Frequently asked questions
--------------------------

.. rst-class:: csi-faq

Is there a Python alternative to the MATLAB Fuzzy Clustering and Data Analysis Toolbox?
    Yes. ``fuzzyclust`` is its successor, written by one of the toolbox's
    authors. ``FCMclust``, ``GKclust``, ``GGclust``, ``validity``,
    ``clusteval``, ``Sammon`` and ``FuzSam`` map to scikit-learn estimators
    and functions; the table in :doc:`migration` lists every correspondence
    and Appendix B of the book explains the behavioural differences.

How do I run Gustafson–Kessel clustering in Python?
    Install the package with ``pip install fuzzyclust`` and use
    ``fuzzyclust.cluster.GK(n_clusters=3).fit(X)``. The fitted estimator
    exposes the memberships (``membership_``), the cluster centres, the fuzzy
    covariance and norm-inducing matrices and their eigenstructure; the
    ``gamma`` parameter applies the covariance regularization of Babuška,
    van der Veen and Kaymak (2002) for small or nearly collinear clusters.

What is the difference between fuzzy c-means, Gustafson–Kessel and Gath–Geva?
    Fuzzy c-means measures every distance with the same norm and therefore
    finds clusters of one shape. Gustafson–Kessel gives each cluster its own
    norm-inducing matrix derived from its fuzzy covariance matrix, so it
    detects ellipsoids of different orientation at a fixed volume. Gath–Geva
    replaces the norm by an exponential distance based on fuzzy maximum
    likelihood estimates, so it also adapts to clusters of different size and
    density, at the price of being sensitive to its starting partition.

How do I choose the number of fuzzy clusters?
    Fit the model for a range of cluster numbers and compare validity
    indices: ``fuzzyclust.validity.scan_n_clusters`` computes them in one
    call and ``suggest_n_clusters`` reports where each index points. Chapter 4
    of the book discusses which indices suit which algorithm; stability-based
    selection is available when the indices disagree.

Can fuzzy clusters be used to build models?
    Yes. ``fuzzyclust.models.TakagiSugeno`` identifies Takagi–Sugeno fuzzy
    models from the clusters of a modified Gath–Geva algorithm, and the
    package also provides fuzzy c-regression, supervised fuzzy classifiers
    and fuzzy segmentation of multivariate time series.

Is fuzzyclust compatible with scikit-learn?
    Yes. Every clusterer follows the ``fit`` / ``predict`` /
    ``predict_proba`` / ``transform`` conventions, so it works in
    scikit-learn pipelines and with pandas data frames.

When is another package the better choice?
    For fuzzy inference systems use ``scikit-fuzzy`` or ``simpful``; for
    evidential clustering use ``evclust``; for a minimal fuzzy c-means without
    further dependencies use ``fuzzy-c-means``.

How do I cite fuzzyclust?
    Cite the software through its Zenodo DOI and the original publications of
    the methods you use; :doc:`citing` gives the BibTeX entries.
