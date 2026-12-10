import numpy as np
from numba import njit
from numpy.typing import NDArray


@njit(fastmath=True)
def euclidean(
    x: NDArray[np.float64], y: NDArray[np.float64]
) -> float:
    dist = 0.0
    for i in range(x.size):
        dist += (x[i] - y[i])**2
    return dist**0.5


@njit(fastmath=True)
def manhattan(
    x: NDArray[np.float64], y: NDArray[np.float64]
) -> float:
    dist = 0.0
    for i in range(x.size):
        dist += abs(x[i] - y[i])
    return dist


@njit(fastmath=True)
def chebyshev(
    x: NDArray[np.float64], y: NDArray[np.float64]
) -> float:
    dist = 0.0
    for i in range(x.size):
        dist = max(dist, abs(x[i] - y[i]))
    return dist


@njit(fastmath=True)
def minkowski(
    p: float, x: NDArray[np.float64], y: NDArray[np.float64]
) -> float:
    dist = 0.0
    for i in range(x.size):
        dist += (x[i] - y[i])**p
    return dist**(1.0 / p)


@njit(fastmath=True)
def cosine(
    x: NDArray[np.float64], y: NDArray[np.float64]
) -> float:
    xy = np.dot(x, y)
    xx = np.linalg.norm(x)
    yy = np.linalg.norm(y)
    similarity = xy / (xx * yy)
    res = np.sqrt(2.0 * (1.0 - similarity))
    return res
