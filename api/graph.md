> Graph-based fuzzy clustering. Prototype-based algorithms describe a cluster by a simple geometrical object and therefore fail on arbitrarily shaped groups.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/graph.html

# `fuzzyclust.graph`

Graph-based fuzzy clustering.

Prototype-based algorithms describe a cluster by a simple geometrical object and therefore fail on arbitrarily shaped groups. The methods of this sub-package start from a graph over the samples instead:

- [`MSTClustering`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.MSTClustering.html#fuzzyclust.graph.MSTClustering) – hybrid minimal spanning tree / Gath–Geva clustering: cut inconsistent tree edges (Zahn’s criteria), split further by the fuzzy hypervolume criterion, refine with GG (Vathy-Fogarassy, Feil, Abonyi 2005);

- [`GeodesicFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.GeodesicFCM.html#fuzzyclust.graph.GeodesicFCM) – fuzzy c-medoids with geodesic (shortest-path) distances on a k-nearest-neighbor graph (Feil, Abonyi, Algorithm II);

- [`IsomapFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.IsomapFCM.html#fuzzyclust.graph.IsomapFCM) – fuzzy c-means on the Isomap projection with re-projected centers (Feil, Abonyi, Algorithm I);

- [`minimum_spanning_tree()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.minimum_spanning_tree.html#fuzzyclust.graph.minimum_spanning_tree), [`neighbors_graph()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.neighbors_graph.html#fuzzyclust.graph.neighbors_graph), [`geodesic_distances()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.geodesic_distances.html#fuzzyclust.graph.geodesic_distances), [`isomap_embedding()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.isomap_embedding.html#fuzzyclust.graph.isomap_embedding), [`fuzzy_cluster_similarity()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.fuzzy_cluster_similarity.html#fuzzyclust.graph.fuzzy_cluster_similarity) – the graph utilities behind them;

- [`plot_mst()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.plot_mst.html#fuzzyclust.graph.plot_mst), [`plot_neighbors_graph()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.plot_neighbors_graph.html#fuzzyclust.graph.plot_neighbors_graph), [`plot_geodesic_path()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.plot_geodesic_path.html#fuzzyclust.graph.plot_geodesic_path), [`plot_similarity_dendrogram()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.plot_similarity_dendrogram.html#fuzzyclust.graph.plot_similarity_dendrogram) – matplotlib helpers;

- [`make_chained_blobs()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.make_chained_blobs.html#fuzzyclust.graph.make_chained_blobs), [`make_density_blobs()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.make_density_blobs.html#fuzzyclust.graph.make_density_blobs), [`make_s_curve()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.make_s_curve.html#fuzzyclust.graph.make_s_curve) – data generators.

Everything is built on [`scipy.sparse.csgraph`](https://docs.scipy.org/doc/scipy/reference/sparse.csgraph.html#module-scipy.sparse.csgraph); `networkx` is an optional backend of [`minimum_spanning_tree()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.minimum_spanning_tree.html#fuzzyclust.graph.minimum_spanning_tree) only (`pipinstallfuzzyclust[graph]`).

Minimal spanning tree based hybrid clustering and geodesic-distance fuzzy c-medoids.

## Classes

| [`MSTClustering`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.MSTClustering.html#fuzzyclust.graph.MSTClustering)([n_clusters, threshold, ...]) | Hybrid clustering with a minimal spanning tree and Gath--Geva models. |
|---|---|
| [`GeodesicFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.GeodesicFCM.html#fuzzyclust.graph.GeodesicFCM)([n_clusters, n_neighbors, ...]) | Geodesic-distance-based fuzzy c-medoid clustering (Feil and Abonyi, Algorithm II). |
| [`IsomapFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.IsomapFCM.html#fuzzyclust.graph.IsomapFCM)([n_clusters, n_components, ...]) | Fuzzy c-means on the Isomap projection (Feil and Abonyi, Algorithm I). |

## Functions

| [`minimum_spanning_tree`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.minimum_spanning_tree.html#fuzzyclust.graph.minimum_spanning_tree)(X[, backend]) | Euclidean minimal spanning tree of the samples. |
|---|---|
| [`fuzzy_cluster_similarity`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.fuzzy_cluster_similarity.html#fuzzyclust.graph.fuzzy_cluster_similarity)(U) | Pairwise similarity of fuzzy clusters seen as fuzzy sets over the samples. |
| [`neighbors_graph`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.neighbors_graph.html#fuzzyclust.graph.neighbors_graph)(X[, n_neighbors, radius]) | Symmetric $k$-nearest-neighbor (or $\varepsilon$-radius) graph with Euclidean weights. |
| [`geodesic_distances`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.geodesic_distances.html#fuzzyclust.graph.geodesic_distances)(X[, n_neighbors, radius, ...]) | Graph (geodesic) distances between all pairs of samples, Isomap style. |
| [`isomap_embedding`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.isomap_embedding.html#fuzzyclust.graph.isomap_embedding)(D[, n_components]) | Classical multidimensional scaling of a (geodesic) distance matrix (the Isomap projection). |
| [`plot_mst`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.plot_mst.html#fuzzyclust.graph.plot_mst)(X, model[, ax, labels, show_cuts, ...]) | Draw the minimal spanning tree of a fitted [`MSTClustering`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.MSTClustering.html#fuzzyclust.graph.MSTClustering). |
| [`plot_neighbors_graph`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.plot_neighbors_graph.html#fuzzyclust.graph.plot_neighbors_graph)(X, graph[, ax, labels, ...]) | Draw a neighborhood graph (sparse adjacency) over the data. |
| [`plot_geodesic_path`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.plot_geodesic_path.html#fuzzyclust.graph.plot_geodesic_path)(X, graph, source, target) | Highlight the shortest graph path between two samples and the Euclidean chord. |
| [`plot_similarity_dendrogram`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.plot_similarity_dendrogram.html#fuzzyclust.graph.plot_similarity_dendrogram)(S[, ax, method, ...]) | Dendrogram of fuzzy clusters built from their similarity matrix. |
| [`make_chained_blobs`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.make_chained_blobs.html#fuzzyclust.graph.make_chained_blobs)([n_samples_per_blob, ...]) | Two Gaussian blobs connected by a sparse chain of points (the *chaining effect*). |
| [`make_density_blobs`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.make_density_blobs.html#fuzzyclust.graph.make_density_blobs)([sizes, spreads, ...]) | A diffuse cluster next to two tight ones (very different densities). |
| [`make_s_curve`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.make_s_curve.html#fuzzyclust.graph.make_s_curve)([n_samples, noise, random_state]) | Points on the three-dimensional S-curve, a two-dimensional manifold (wraps scikit-learn). |
