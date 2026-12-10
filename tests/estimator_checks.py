"""
Helpers for running scikit-learn estimator checks on tda-mapper estimators.
"""

from collections.abc import Iterator
from typing import Any

from sklearn.utils.estimator_checks import check_estimator

# `check_dtype_object` requires estimators to reject object-dtype input.
# tda-mapper's estimators intentionally accept arbitrary objects when the
# chosen cover and clustering can handle them, as documented on
# `MapperAlgorithm`, so this check does not apply.
_SKIPPED_CHECKS = {"check_dtype_object"}


def iter_estimator_checks(estimator: Any) -> Iterator[Any]:
    """
    Yield the applicable scikit-learn estimator checks for ``estimator``.
    """
    for est, check in check_estimator(estimator, generate_only=True):
        name = getattr(getattr(check, "func", check), "__name__", "")
        if name in _SKIPPED_CHECKS:
            continue
        yield est, check
