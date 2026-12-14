from __future__ import annotations

from metrics.core import _BaseMetrics
from metrics.regression_metrics import POINT_REGRESSION_METRICS


class PointRegressionMetrics(_BaseMetrics):
    required_columns: tuple[str, ...] = ("actual", "predicted")

    metric_definitions = POINT_REGRESSION_METRICS
