"""
Unit tests for the metrics module.
"""

import math

import numpy as np
import pytest

from tdamapper.utils.metrics import (
    chebyshev,
    cosine,
    euclidean,
    get_metric,
    get_supported_metrics,
    manhattan,
    minkowski,
)
from tests.test_utils import (
    dataset_empty,
    dataset_grid,
    dataset_random,
    dataset_simple,
    dataset_two_lines,
)

EMPTY = dataset_empty()

SIMPLE = dataset_simple()

TWO_LINES = dataset_two_lines(100)

GRID = dataset_grid(10)

RANDOM = dataset_random(2, 100)


def _check_values(m1, m2, a, b):
    m1_div_by_zero = False
    m1_is_nan = False

    m2_div_by_zero = False
    m2_is_nan = False

    try:
        m1_value = m1(a, b)
        if np.isnan(m1_value):
            m1_is_nan = True
    except ZeroDivisionError:
        m1_div_by_zero = True
    try:
        m2_value = m2(a, b)
        if np.isnan(m2_value):
            m2_is_nan = True
    except ZeroDivisionError:
        m2_div_by_zero = True
    assert m1_div_by_zero == m2_div_by_zero
    assert m1_is_nan == m2_is_nan
    if m1_div_by_zero or m2_div_by_zero:
        return True
    if m1_is_nan or m2_is_nan:
        return True
    return math.isclose(m1_value, m2_value)


@pytest.mark.parametrize("data", [SIMPLE, TWO_LINES, GRID, RANDOM])
@pytest.mark.parametrize(
    "m1, m2",
    [
        (euclidean(), get_metric("euclidean")),
        (manhattan(), get_metric("manhattan")),
        (chebyshev(), get_metric("chebyshev")),
        (manhattan(), get_metric("minkowski", p=1)),
        (euclidean(), get_metric("minkowski", p=2)),
        (minkowski(p=2.5), get_metric("minkowski", p=2.5)),
        (minkowski(p=3), get_metric("minkowski", p=3)),
        (chebyshev(), get_metric("minkowski", p=float("inf"))),
        (cosine(), get_metric("cosine")),
    ],
)
def test_metrics(m1, m2, data):
    for a in data:
        for b in data:
            assert _check_values(m1, m2, a, b)


def test_supported_metrics():
    expected_metrics = [
        "euclidean",
        "manhattan",
        "chebyshev",
        "cosine",
        "minkowski",
    ]
    supported_metrics = get_supported_metrics()
    assert set(supported_metrics) == set(expected_metrics)


def test_non_existent_metric():
    with pytest.raises(ValueError):
        get_metric("non_existent_metric")


def test_euclidean():
    u = np.array([0.0, 1.0, 2.0, 3.0])
    v = np.array([1.0, 2.0, 3.0, 4.0])
    assert euclidean()(u, u) == 0.0
    assert euclidean()(u, v) == 2.0


def test_manhattan():
    u = np.array([0.0, 1.0, 2.0, 3.0])
    v = np.array([1.0, 2.0, 3.0, 4.0])
    assert manhattan()(u, u) == 0.0
    assert manhattan()(u, v) == 4.0


def test_chebyshev():
    u = np.array([0.0, 1.0, 2.0, 3.0])
    v = np.array([1.0, 2.0, 3.0, 4.0])
    assert chebyshev()(u, u) == 0.0
    assert chebyshev()(u, v) == 1.0


def test_cosine():
    u = np.array([0.0, 1.0])
    v = np.array([1.0, 0.0])
    assert cosine()(u, u) == 0.0
    assert cosine()(u, v) == math.sqrt(2.0)


@pytest.mark.parametrize("dataset", [SIMPLE, TWO_LINES, GRID, RANDOM])
def test_cosine_self_distance_is_zero(dataset):
    """
    Cosine distance must be zero for a point compared against itself.

    Floating-point rounding used to make the similarity slightly larger than
    one, producing NaN or a small positive distance for identical vectors.
    """
    c = cosine()
    for point in dataset:
        assert c(point, point) == 0.0


def test_cosine_zero_vector():
    c = cosine()
    zero = np.zeros(3)
    v = np.array([1.0, 0.0, 0.0])
    assert c(zero, zero) == 0.0
    assert c(zero, v) == 1.0
    assert c(v, zero) == 1.0


def test_minkowski():
    u = np.array([0.0, 1.0, 2.0, 3.0])
    v = np.array([1.0, 2.0, 3.0, 4.0])
    assert minkowski(p=1)(u, v) == 4.0
    assert minkowski(p=2)(u, v) == 2.0
