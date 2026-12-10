import numpy as np
from numba import njit
from numpy.typing import NDArray


@njit(fastmath=True)
def euclidean(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    dist = 0.0
    for i in range(x.size):
        dist += (x[i] - y[i]) ** 2
    return dist**0.5


@njit(fastmath=True)
def manhattan(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    dist = 0.0
    for i in range(x.size):
        dist += abs(x[i] - y[i])
    return dist


@njit(fastmath=True)
def chebyshev(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    dist = 0.0
    for i in range(x.size):
        dist = max(dist, abs(x[i] - y[i]))
    return dist


@njit(fastmath=True)
def minkowski(p: float, x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    dist = 0.0
    for i in range(x.size):
        dist += abs(x[i] - y[i]) ** p
    return dist ** (1.0 / p)


@njit
def cosine(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    xx = np.linalg.norm(x)
    yy = np.linalg.norm(y)
    if xx == 0.0 or yy == 0.0:
        # The cosine distance is undefined when a vector has zero norm.
        # Treat two zero vectors as identical and a zero vector as
        # orthogonal to any non-zero vector.
        return 0.0 if (xx == 0.0 and yy == 0.0) else 1.0
    # Compare the normalized vectors directly. This avoids the cancellation
    # in 2 * (1 - similarity), which can produce a small non-zero distance
    # (or the square root of a negative number) for identical vectors.
    # `fastmath` is deliberately disabled here: its reassociation can make
    # x / ||x|| and y / ||y|| differ in the last bits even when x == y.
    diff = x / xx - y / yy
    return (diff * diff).sum() ** 0.5
