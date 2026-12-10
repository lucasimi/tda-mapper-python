"""
Smoke test for the Quick Start example in the README.
"""

import networkx as nx
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_circles
from sklearn.decomposition import PCA

from tdamapper.cover import CubicalCover
from tdamapper.learn import MapperAlgorithm


def test_quick_start_pipeline():
    X, _ = make_circles(n_samples=500, noise=0.05, factor=0.3, random_state=42)
    y = PCA(2, random_state=42).fit_transform(X)
    cover = CubicalCover(n_intervals=10, overlap_frac=0.3)
    clustering = DBSCAN()
    graph = MapperAlgorithm(cover, clustering).fit_transform(X, y)
    assert isinstance(graph, nx.Graph)
    assert graph.number_of_nodes() > 0
    assert graph.number_of_edges() > 0
