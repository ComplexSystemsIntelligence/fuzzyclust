# C The example gallery

> Every algorithm of the toolbox has at least one runnable example script. The scripts generate their own data, explain the method in their comments, and end with a study of the main parameters.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/book/c-the-example-gallery.html

## Appendix C
The example gallery

Every algorithm of the toolbox has at least one runnable example script. The scripts generate their own data, explain the method in their comments, and end with a study of the main parameters. The same scripts produce the gallery of the online documentation, the Jupyter notebooks, and every computed figure and code listing of this book. The tables below list them by folder of examples/, with the first figure of the book that each script produced.

### C.1 Core partitioning algorithms and validity

Folder examples/01_clustering/. The methods are described in chapter [3](https://complexsystemsintelligence.github.io/fuzzyclust/book/03-hard-and-fuzzy-partitioning-algorithms.html#partitioning-algorithms).



|  |
|---|
| Script | Topic | Figure |
|  |
|  |  |  |
| plot_01_fcm_basics.py | Fuzzy c-means: memberships and the fuzziness exponent | [1.3](https://complexsystemsintelligence.github.io/fuzzyclust/book/01-introduction.html#the-first-session-fuzzy-cmeans-on-three-gaussian-clusters) |
|  |  |  |
| plot_02_hard_vs_fuzzy.py | Hard versus fuzzy partitions: k-means, k-medoids, and FCM | [3.7](https://complexsystemsintelligence.github.io/fuzzyclust/book/03-hard-and-fuzzy-partitioning-algorithms.html#the-information-a-fuzzy-partition-carries-beyond-the-labels) |
|  |  |  |
| plot_03_gk_ellipses.py | Gustafson–Kessel: clusters with their own shape | [3.8](https://complexsystemsintelligence.github.io/fuzzyclust/book/03-hard-and-fuzzy-partitioning-algorithms.html#three-elongated-clusters) |
|  |  |  |
| plot_04_gg_densities.py | Gath–Geva: clusters of different size and density | [3.12](https://complexsystemsintelligence.github.io/fuzzyclust/book/03-hard-and-fuzzy-partitioning-algorithms.html#clusters-of-very-different-size-and-density) |
|  |  |  |
| plot_05_validity_scan.py | Choosing the number of clusters with validity indices | [4.3](https://complexsystemsintelligence.github.io/fuzzyclust/book/04-cluster-validity-and-the-number.html#validity-scan-of-fcm-on-five-gaussian-clusters-indices-minmax-scaled-to-) |
|  |  |  |
| plot_06_predict_new_data.py | Applying a fitted model to new data | [3.14](https://complexsystemsintelligence.github.io/fuzzyclust/book/03-hard-and-fuzzy-partitioning-algorithms.html#the-membership-function-learned-from-the-same-training-data-by-four-algorithms) |
|  |  |  |
| plot_07_motorcycle_scaling.py | Feature scaling on real data: the motorcycle data set | [2.6](https://complexsystemsintelligence.github.io/fuzzyclust/book/02-foundations-of-prototype-based-clustering.html#gustafsonkessel-clustering-of-the-motorcycle-data-without-scaling-left-after-range-scaling-middle-and-after-variance-scaling-right-with-the-prototypes-shown-in-the-original-units) |
|  |  |  |
| plot_08_sklearn_pandas_workflow.py | Working with pandas and scikit-learn: pipelines, DataFrames, and model selection | [2.8](https://complexsystemsintelligence.github.io/fuzzyclust/book/02-foundations-of-prototype-based-clustering.html#xiebeni-index-of-fcm-on-heldout-folds-of-the-standardized-iris-data-for-several-c-and-m-computed-inside-gridsearchcv-with-predictproba) |
|  |  |  |
| plot_09_fuzziness_exponent.py | The fuzziness exponent m: from crisp cells to uniform memberships | [3.5](https://complexsystemsintelligence.github.io/fuzzyclust/book/03-hard-and-fuzzy-partitioning-algorithms.html#membership-in-the-cluster-of-v-along-the-line-to-v-for-five-exponents) |
|  |  |  |
| plot_10_initialisation_restarts.py | Local optima and restarts: initializing Gustafson–Kessel on crossing lines | [2.7](https://complexsystemsintelligence.github.io/fuzzyclust/book/02-foundations-of-prototype-based-clustering.html#final-objective-of-gustafsonkessel-on-three-line-segments-for-twenty-outer-seeds-and-four-initialization-strategies) |
|  |  |  |
| plot_11_distance_norms.py | Distance norms: Euclidean, diagonal, and Mahalanobis fuzzy c-means | [2.5](https://complexsystemsintelligence.github.io/fuzzyclust/book/02-foundations-of-prototype-based-clustering.html#fuzzy-cmeans-with-four-norms-on-three-clusters-of-identical-elongated-shape) |
|  |  |  |
| plot_12_fuzzifiers_annealing.py | What makes a partition fuzzy: fuzzifiers, regularization, and annealing | [3.16](https://complexsystemsintelligence.github.io/fuzzyclust/book/03-hard-and-fuzzy-partitioning-algorithms.html#memberships-of-three-clusters-with-prototypes-at-and-on-a-line-under-four-fuzzification-mechanisms) |
|  |  |  |
| plot_13_subtractive_clustering.py | Subtractive clustering: the number and location of clusters from density | [3.20](https://complexsystemsintelligence.github.io/fuzzyclust/book/03-hard-and-fuzzy-partitioning-algorithms.html#subtractive-clustering-and-the-mountain-method-on-eight-elongated-groups) |
|  |  |  |
| plot_14_merging_stability.py | Three routes to the number of clusters: merging, validity scan, and stability | [4.4](https://complexsystemsintelligence.github.io/fuzzyclust/book/04-cluster-validity-and-the-number.html#compatible-cluster-merging-with-the-similarity-criterion-on-five-groups) |
|  |  |  |
|  |

### C.2 Visualization of fuzzy clusters

Folder examples/02_visualization/. The methods are described in chapter [5](https://complexsystemsintelligence.github.io/fuzzyclust/book/05-visualization-of-fuzzy-clustering-results.html#visualization).



|  |
|---|
| Script | Topic | Figure |
|  |
|  |  |  |
| plot_01_pca_vs_sammon.py | PCA versus Sammon mapping: preserving variance or distances | [5.3](https://complexsystemsintelligence.github.io/fuzzyclust/book/05-visualization-of-fuzzy-clustering-results.html#pca-keeps-the-directions-of-largest-spread-and-lets-clusters-that-differ-in-the-discarded-directions-overlap-the-sammon-mapping-started-from-the-same-configuration-bends-the-picture-until-the-interpoint-distances-match-which-separates-the-five-groups-and-halves-the-stress) |
|  |  |  |
| plot_02_fuzzy_sammon.py | Fuzzy Sammon mapping: projecting clusters, not just data | [5.5](https://complexsystemsintelligence.github.io/fuzzyclust/book/05-visualization-of-fuzzy-clustering-results.html#three-elongated-clusters-in-four-dimensions) |
|  |  |  |
| plot_03_fuzzy_som.py | Fuzzy self-organizing map: ordered prototypes by regularized FCM | [5.8](https://complexsystemsintelligence.github.io/fuzzyclust/book/05-visualization-of-fuzzy-clustering-results.html#a-chain-of-seven-prototypes-on-a-noisy-helix) |
|  |  |  |
| plot_04_cluster_number_validation.py | Visual validation of the number of clusters with FUZZSAM | [5.14](https://complexsystemsintelligence.github.io/fuzzyclust/book/05-visualization-of-fuzzy-clustering-results.html#fuzzsam-pictures-of-fcm-partitions-of-the-breast-cancer-data-with-two-three-and-four-clusters-colors-diagnosis) |
|  |  |  |
|  |

### C.3 Model identification

Folder examples/03_models/. The methods are described in chapter [8](https://complexsystemsintelligence.github.io/fuzzyclust/book/08-clustering-for-model-identification.html#clustering-for-model-identification).



|  |
|---|
| Script | Topic | Figure |
|  |
|  |  |  |
| plot_01_ts_sinc.py | Takagi–Sugeno model of a static nonlinearity: clusters become rules | [8.5](https://complexsystemsintelligence.github.io/fuzzyclust/book/08-clustering-for-model-identification.html#four-rules-identified-by-modified-gathgeva-clustering-on-the-sinc-function) |
|  |  |  |
| plot_02_ts_dynamic_plant.py | Identification of a nonlinear dynamic system with free-run validation | [8.9](https://complexsystemsintelligence.github.io/fuzzyclust/book/08-clustering-for-model-identification.html#the-secondorder-plant-is-identified-on-data-with-a-random-input-left-part-and-validated-on-data-with-a-sinusoidal-input-right-part) |
|  |  |  |
| plot_03_ts_mimo.py | MIMO Takagi–Sugeno model with local MIMO ARX consequents | [8.14](https://complexsystemsintelligence.github.io/fuzzyclust/book/08-clustering-for-model-identification.html#freerun-simulation-of-the-threerule-mimo-ts-model-on-validation-data-with-random-step-inputs-both-outputs-are-simulated-jointly) |
|  |  |  |
| plot_04_fcrm_switching.py | Fuzzy c-regression models: switching regression with crossing lines | [8.17](https://complexsystemsintelligence.github.io/fuzzyclust/book/08-clustering-for-model-identification.html#two-crossing-lines-fcm-cuts-the-points-into-two-halves-gk-follows-the-lines-with-two-elongated-ellipsoids-and-fcrm-clusters-the-pairs-with-regression-prototypes-and-recovers-the-lines-themselves) |
|  |  |  |
| plot_05_supervised_classifier.py | Supervised fuzzy clustering: classifier rules that carry class probabilities | [8.21](https://complexsystemsintelligence.github.io/fuzzyclust/book/08-clustering-for-model-identification.html#decision-regions-of-the-fuzzy-classifier-with-two-rules-left-and-four-rules-right-on-two-classes-made-of-two-blobs-each-dashed-ellipses-are-the-extents-of-the-rules) |
|  |  |  |
| plot_06_fuzzy_partition_tree.py | Supervised fuzzy partitions as a priori discretization for decision trees | [8.26](https://complexsystemsintelligence.github.io/fuzzyclust/book/08-clustering-for-model-identification.html#supervised-fuzzy-partition-top-and-ruspini-partition-bottom-of-three-features-with-the-classconditional-samples-as-rugs) |
|  |  |  |
| plot_07_hinging_tree.py | Hinging-hyperplane regression tree identified by fuzzy c-regression | [8.29](https://complexsystemsintelligence.github.io/fuzzyclust/book/08-clustering-for-model-identification.html#one-hinge-from-fcrm-with-two-models-on-one-input-the-two-lines-dashed-the-hinge-function-black-and-the-memberships-of-the-two-models-which-are-the-fuzzy-operating-regions) |
|  |  |  |
|  |

### C.4 Time-series analysis

Folder examples/04_timeseries/. The methods are described in chapter [9](https://complexsystemsintelligence.github.io/fuzzyclust/book/09-clustering-of-time-series.html#clustering-of-time-series).



|  |
|---|
| Script | Topic | Figure |
|  |
|  |  |  |
| plot_01_fuzzy_segmentation.py | Fuzzy segmentation of a multivariate time series | [9.4](https://complexsystemsintelligence.github.io/fuzzyclust/book/09-clustering-of-time-series.html#the-six-observed-variables-of-the-synthetic-series-change-regime-at-the-dashed-lines-the-first-change-alters-only-the-correlation-and-is-visible-in-no-single-variable) |
|  |  |  |
| plot_02_bottom_up_vs_fuzzy.py | Bottom-up segmentation with PCA models versus fuzzy segmentation | [9.9](https://complexsystemsintelligence.github.io/fuzzyclust/book/09-clustering-of-time-series.html#the-borders-found-by-the-bottomup-algorithm-with-the-q-cost-by-the-bottomup-algorithm-with-the-t-cost-and-by-the-fuzzy-segmentation-all-with-four-segments-are-compared-with-the-true-change-points-gray-dashed-lines) |
|  |  |  |
| plot_03_fnn_model_order.py | Model-order selection by false nearest neighbors with a cluster-based threshold | [9.11](https://complexsystemsintelligence.github.io/fuzzyclust/book/09-clustering-of-time-series.html#the-polymerization-reactor-benchmark-is-driven-by-a-random-initiator-flow-top-and-observed-through-the-molecular-weight-bottom) |
|  |  |  |
| plot_04_chaotic_reconstruction.py | State-space reconstruction and prediction of a chaotic time series | [9.16](https://complexsystemsintelligence.github.io/fuzzyclust/book/09-clustering-of-time-series.html#the-rossler-system-is-observed-through-x-left-its-true-attractor-is-shown-in-the-xx-plane-right) |
|  |  |  |
| plot_05_mixed_input_structure.py | Model-free structure selection with mixed discrete and continuous inputs | [9.21](https://complexsystemsintelligence.github.io/fuzzyclust/book/09-clustering-of-time-series.html#the-variancecomplexity-tradeoff-is-plotted-for-the-best-structures-of-the-mixedinput-problem-the-framed-dip-is-the-recommended-structure-xxxx) |
|  |  |  |
|  |

### C.5 Graph-based clustering

Folder examples/05_graph/. The methods are described in chapter [7](https://complexsystemsintelligence.github.io/fuzzyclust/book/07-graph-based-fuzzy-clustering.html#graphbased-fuzzy-clustering).



|  |
|---|
| Script | Topic | Figure |
|  |
|  |  |  |
| plot_01_mst_clustering.py | Minimal spanning tree clustering: cutting, splitting, and Gath–Geva refinement | [7.3](https://complexsystemsintelligence.github.io/fuzzyclust/book/07-graph-based-fuzzy-clustering.html#the-minimal-spanning-tree-of-two-groups-joined-by-a-chain-left-and-the-single-edge-that-zahns-local-criterion-removes-right-dashed-the-chain-stays-attached-to-one-group) |
|  |  |  |
| plot_02_mst_cut_criteria.py | Inconsistent edges: Zahn’s criteria and the neighborhood depth | [7.7](https://complexsystemsintelligence.github.io/fuzzyclust/book/07-graph-based-fuzzy-clustering.html#length-criteria-on-a-diffuse-group-and-two-tight-groups) |
|  |  |  |
| plot_03_mst_validation.py | Number of clusters: volume-based validity and fuzzy cluster similarity | [7.10](https://complexsystemsintelligence.github.io/fuzzyclust/book/07-graph-based-fuzzy-clustering.html#volumebased-validity-indices-of-the-mstgg-partitions-of-four-groups-against-the-number-of-clusters-fuzzy-hypervolume-partition-density-average-partition-density-and-the-relative-decrease-of-the-hypervolume-with-the-default-minimum-gain-dashed-the-dotted-line-is-the-number-the-automatic-run-picks) |
|  |  |  |
| plot_04_geodesic_fcm.py | Geodesic-distance-based fuzzy clustering versus fuzzy c-means | [7.13](https://complexsystemsintelligence.github.io/fuzzyclust/book/07-graph-based-fuzzy-clustering.html#fuzzy-cmeans-top-and-geodesic-cmedoids-with-k-bottom-with-the-neighborhood-graph-and-the-bridge-of-the-twocomponent-cases-on-two-spiral-arms-two-moons-and-two-rings-only-the-geodesic-clusters-follow-the-manifolds) |
|  |  |  |
| plot_05_geodesic_path_isomap.py | Geodesic paths, the S-curve, and clustering of the Isomap projection | [7.17](https://complexsystemsintelligence.github.io/fuzzyclust/book/07-graph-based-fuzzy-clustering.html#shortest-paths-in-the-neighborhood-graph-of-the-spiral-along-one-arm-from-its-inner-to-its-outer-end-left-and-between-the-closest-outer-pair-of-samples-of-different-arms-right-the-dotted-lines-are-the-euclidean-chords) |
|  |  |  |
|  |

### C.6 Possibilistic, noise, kernel, and shape-prototype extensions

Folder examples/06_extensions/. The methods are described in chapter [6](https://complexsystemsintelligence.github.io/fuzzyclust/book/06-robust-and-shape-oriented-variants.html#robust-and-shapeoriented-variants).



|  |
|---|
| Script | Topic | Figure |
|  |
|  |  |  |
| plot_01_pcm_typicality.py | Possibilistic c-means: typicalities, scales and coincident clusters | [6.4](https://complexsystemsintelligence.github.io/fuzzyclust/book/06-robust-and-shape-oriented-variants.html#fcm-memberships-left-and-pcm-typicalities-middle-on-three-groups-with-outliers-the-fcm-contours-tile-the-plane-and-the-centers-are-pulled-outward-the-pcm-contours-are-bumps-around-the-prototypes) |
|  |  |  |
| plot_02_pfcm_trade_off.py | Possibilistic fuzzy c-means: memberships and typicalities together | [6.8](https://complexsystemsintelligence.github.io/fuzzyclust/book/06-robust-and-shape-oriented-variants.html#pfcm-on-the-noisy-blobs-the-memberships-left-sum-to-one-and-partition-the-plane-the-typicalities-right-are-bumps-around-the-prototypes-and-flag-the-outliers) |
|  |  |  |
| plot_03_noise_clustering.py | Noise clustering: a virtual cluster at constant distanceδ | [6.11](https://complexsystemsintelligence.github.io/fuzzyclust/book/06-robust-and-shape-oriented-variants.html#fcm-left-and-noise-clustering-with-middle-on-the-noisy-blobs-the-dashed-circles-have-radius-and-the-gray-samples-are-labeled-noise) |
|  |  |  |
| plot_04_kernel_fcm.py | Kernel fuzzy c-means: rings and moons through the kernel trick | [6.15](https://complexsystemsintelligence.github.io/fuzzyclust/book/06-robust-and-shape-oriented-variants.html#fcm-left-and-kernel-fcm-with-featurespace-prototypes-right-on-two-rings-top-and-two-moons-bottom-contours-of-the-maximal-membership-evaluated-through-the-kernelized-distance) |
|  |  |  |
| plot_05_fuzzy_c_varieties.py | Fuzzy c-varieties: lines as prototypes, and the elliptotype compromise | [6.19](https://complexsystemsintelligence.github.io/fuzzyclust/book/06-robust-and-shape-oriented-variants.html#three-lines-through-one-point-fcm-tiles-the-plane-left-gk-cuts-the-lines-into-ellipsoidal-pieces-middle-and-fuzzy-clines-finds-the-lines-right) |
|  |  |  |
| plot_06_fuzzy_c_shells.py | Fuzzy c-shells: circles as prototypes | [6.22](https://complexsystemsintelligence.github.io/fuzzyclust/book/06-robust-and-shape-oriented-variants.html#fcm-on-two-concentric-rings-left-and-fcss-on-the-same-rings-middle-and-on-three-circles-two-of-which-intersect-right-the-fitted-circles-and-their-centers-are-drawn) |
|  |  |  |
| plot_07_feature_weighting.py | Learning which features matter: SCAD and the weighted FCM | [6.30](https://complexsystemsintelligence.github.io/fuzzyclust/book/06-robust-and-shape-oriented-variants.html#two-informative-and-six-noise-features) |
|  |  |  |
| plot_08_volume_prototypes.py | Volume prototypes and adaptive cluster merging | [6.26](https://complexsystemsintelligence.github.io/fuzzyclust/book/06-robust-and-shape-oriented-variants.html#fcm-left-and-fuzzy-clustering-with-volume-prototypes-right-on-a-large-diffuse-group-and-two-small-dense-ones-the-dashed-circles-are-the-cores-inside-which-the-distance-is-zero) |
|  |  |  |
|  |

### C.7 Relational, categorical, and mixed data

Folder examples/07_relational/. The methods are described in chapter [10](https://complexsystemsintelligence.github.io/fuzzyclust/book/10-clustering-relational-categorical-and-mixed.html#relational-and-mixed-data).



|  |
|---|
| Script | Topic | Figure |
|  |
|  |  |  |
| plot_01_rfcm_fcm_duality.py | Relational fuzzy c-means and NERF for non-Euclidean data | [10.4](https://complexsystemsintelligence.github.io/fuzzyclust/book/10-clustering-relational-categorical-and-mixed.html#fcm-on-the-coordinates-left-and-rfcm-on-the-matrix-of-squared-distances-with-its-dual-centers-middle-give-the-same-partition-the-objective-trajectories-coincide-right) |
|  |  |  |
| plot_02_fcmdd_dtw_series.py | Fuzzy c-medoids on dynamic-time-warping dissimilarities of time series | [10.7](https://complexsystemsintelligence.github.io/fuzzyclust/book/10-clustering-relational-categorical-and-mixed.html#three-shape-classes-with-random-time-warps-and-shifts-a-bell-a-step-and-a-double-bump) |
|  |  |  |
| plot_03_kmodes_survey.py | Fuzzy k-modes on categorical survey data | [10.12](https://complexsystemsintelligence.github.io/fuzzyclust/book/10-clustering-relational-categorical-and-mixed.html#fitted-modes-with-the-share-of-the-membership-mass-on-the-mode-left-and-the-matching-dissimilarity-of-the-respondents-to-their-groups-mode-right) |
|  |  |  |
| plot_04_kprototypes_mixed.py | Fuzzy k-prototypes on mixed numeric and categorical data | [10.16](https://complexsystemsintelligence.github.io/fuzzyclust/book/10-clustering-relational-categorical-and-mixed.html#mixed-data-the-numeric-part-colored-by-the-true-group-with-the-planted-centers-as-crosses-left-and-the-planted-modes-of-the-categorical-part-with-their-frequencies-right) |
|  |  |  |
| plot_05_gower_fcmdd_vs_onehot.py | Gower’s dissimilarity versus one-hot encoding for mixed data | [10.19](https://complexsystemsintelligence.github.io/fuzzyclust/book/10-clustering-relational-categorical-and-mixed.html#gowers-dissimilarity-left-and-the-euclidean-distance-of-the-onehot-encoded-records-right-ordered-by-the-true-group) |
|  |  |  |
| plot_06_autocorrelation_series.py | Autocorrelation-based fuzzy clustering of time series | [10.22](https://complexsystemsintelligence.github.io/fuzzyclust/book/10-clustering-relational-categorical-and-mixed.html#two-series-of-each-process-top-and-the-estimated-autocorrelation-functions-of-all-series-of-a-class-with-the-theoretical-one-bottom) |
|  |  |  |
|  |

### C.8 Incomplete, very large, and image data

Folder examples/08_data_realities/. The methods are described in chapter [11](https://complexsystemsintelligence.github.io/fuzzyclust/book/11-incomplete-very-large-and-image.html#incomplete-very-large-and-image-data).



|  |
|---|
| Script | Topic | Figure |
|  |
|  |  |  |
| plot_01_missing_strategies.py | Clustering incomplete data: the four strategies of Hathaway and Bezdek | [11.4](https://complexsystemsintelligence.github.io/fuzzyclust/book/11-incomplete-very-large-and-image.html#the-four-strategies-on-data-with-missing-values) |
|  |  |  |
| plot_02_ocs_imputation.py | Imputation by clustering: accuracy of the completed values | [11.7](https://complexsystemsintelligence.github.io/fuzzyclust/book/11-incomplete-very-large-and-image.html#imputed-against-true-values-with-of-the-values-missing-for-pds-post-hoc-nps-and-ocs-from-a-random-and-from-the-pds-start) |
|  |  |  |
| plot_03_large_data.py | Fuzzy c-means for very large data: rseFCM, spFCM and oFCM | [11.10](https://complexsystemsintelligence.github.io/fuzzyclust/book/11-incomplete-very-large-and-image.html#literal-fcm-and-the-three-schemes-on-samples) |
|  |  |  |
| plot_04_stream_drift.py | Clustering a drifting stream chunk by chunk with partial_fit | [11.13](https://complexsystemsintelligence.github.io/fuzzyclust/book/11-incomplete-very-large-and-image.html#the-first-and-the-last-chunk-of-a-drifting-stream-with-the-true-center-paths-dotted-the-prototype-paths-of-spfcm-with-and-and-the-final-prototypes-of-the-three-models) |
|  |  |  |
| plot_05_image_noise.py | Image segmentation under noise: six spatially constrained FCM variants | [11.16](https://complexsystemsintelligence.github.io/fuzzyclust/book/11-incomplete-very-large-and-image.html#seven-segmentations-of-an-image-with-gaussian-noise) |
|  |  |  |
| plot_06_spatial_alpha_window.py | Spatial FCM: the neighborhood weight and the window size | [11.19](https://complexsystemsintelligence.github.io/fuzzyclust/book/11-incomplete-very-large-and-image.html#enfcm-with-increasing-weight-and-window-size) |
|  |  |  |
|  |

### C.9 Partial supervision, co-clustering, collaboration, and ensembles

Folder examples/09_beyond_unsupervised/. The methods are described in chapter [12](https://complexsystemsintelligence.github.io/fuzzyclust/book/12-beyond-a-single-unsupervised-run.html#beyond-a-single-unsupervised-run).



|  |
|---|
| Script | Topic | Figure |
|  |
|  |  |  |
| plot_01_ssfcm_partial_labels.py | Fuzzy c-means with partial supervision: label fraction and weight | [12.5](https://complexsystemsintelligence.github.io/fuzzyclust/book/12-beyond-a-single-unsupervised-run.html#fcm-splits-the-two-bars-across-left-with-labeled-samples-large-markers-and-the-partition-turns-toward-the-bars-right) |
|  |  |  |
| plot_02_pcca_pairwise_constraints.py | Pairwise constraints: must-link, cannot-link and competitive agglomeration | [12.8](https://complexsystemsintelligence.github.io/fuzzyclust/book/12-beyond-a-single-unsupervised-run.html#the-constraints-that-fcm-violates-top-and-the-partition-of-pcca-with-which-satisfies-all-constraints-bottom-green-mustlink-vermilion-dashed-cannotlink) |
|  |  |  |
| plot_03_fccm_document_term.py | Fuzzy co-clustering of a document–term matrix | [12.11](https://complexsystemsintelligence.github.io/fuzzyclust/book/12-beyond-a-single-unsupervised-run.html#a-shuffled-documentterm-matrix-left-and-the-same-matrix-reordered-by-the-four-fccm-coclusters-right) |
|  |  |  |
| plot_04_collaborative_sites.py | Collaborative fuzzy clustering across three data sites | [12.15](https://complexsystemsintelligence.github.io/fuzzyclust/book/12-beyond-a-single-unsupervised-run.html#the-three-sites-clustered-independently-top-and-with-collaboration-bottom-colors-are-the-clusters-matched-across-the-sites) |
|  |  |  |
| plot_05_ensemble_consensus.py | Consensus of soft clusterings: a library beats a single run | [12.17](https://complexsystemsintelligence.github.io/fuzzyclust/book/12-beyond-a-single-unsupervised-run.html#twenty-weak-members-and-their-consensus-distribution-of-the-member-aris-with-the-consensus-and-the-member-mean-left-coassociation-matrix-ordered-by-the-consensus-right) |
|  |  |  |
| plot_06_ensemble_lifetime.py | The lifetime criterion of evidence accumulation | [12.20](https://complexsystemsintelligence.github.io/fuzzyclust/book/12-beyond-a-single-unsupervised-run.html#evidence-accumulation-on-five-groups-the-consensus-with-the-number-of-clusters-chosen-by-the-lifetime-left-the-coassociation-matrix-middle-and-the-lifetimes-of-k-clusters-right) |
|  |  |  |
|  |
