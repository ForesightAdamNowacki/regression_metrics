from __future__ import annotations

from collections.abc import Callable, ItemsView, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from metrics.logging_config import log_call

MetricFunction = Callable[..., float]
OptimizationDirection = Literal[
    "maximize",
    "minimize",
    "closest_to_zero",
    "descriptive",
]
MetricRange = tuple[float, float]


@dataclass(frozen=True)
class MetricDefinition:
    name: str
    function: MetricFunction
    formula: str
    interpretation: str
    optimization_direction: OptimizationDirection
    expected_range: MetricRange
    uses_weight: bool = False


@dataclass(frozen=True)
class MetricResult:
    name: str
    value: float
    formula: str
    interpretation: str
    n_observations: int
    optimization_direction: OptimizationDirection
    expected_range: MetricRange


class MetricCollection:
    @log_call
    def __init__(self, metrics: Mapping[str, MetricResult]) -> None:
        self._metrics: dict[str, MetricResult] = dict(metrics)

    @log_call
    def _get_metric(self, name: str) -> MetricResult:
        try:
            return self._metrics[name]
        except KeyError as error:
            raise AttributeError(f"Metric '{name}' is not available") from error

    @log_call
    def __getattr__(self, name: str) -> MetricResult:
        return self._get_metric(name)

    @log_call
    def __getitem__(self, name: str) -> MetricResult:
        return self._get_metric(name)

    @log_call
    def __iter__(self) -> Iterator[str]:
        return iter(self._metrics)

    @log_call
    def items(self) -> ItemsView[str, MetricResult]:
        return self._metrics.items()

    @log_call
    def to_dict(self) -> dict[str, MetricResult]:
        return self._metrics.copy()

    @property
    @log_call
    def all(self) -> pd.DataFrame:
        rows: list[dict[str, object]] = [
            {
                "metric": metric.name,
                "value": metric.value,
                "formula": metric.formula,
                "interpretation": metric.interpretation,
                "n_observations": metric.n_observations,
                "optimization_direction": metric.optimization_direction,
                "expected_range": metric.expected_range,
            }
            for metric in self._metrics.values()
        ]
        result: pd.DataFrame = pd.DataFrame(rows)
        return result


class GroupedMetricCollections:
    @log_call
    def __init__(
        self,
        groups: Mapping[tuple[Any, ...], MetricCollection],
        group_columns: list[str],
    ) -> None:
        self._groups: dict[tuple[Any, ...], MetricCollection] = dict(groups)
        self._group_columns: list[str] = group_columns

    @property
    @log_call
    def all(self) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for group_key, metrics in self._groups.items():
            frame: pd.DataFrame = metrics.all.copy()
            for column, value in zip(self._group_columns, group_key, strict=True):
                frame.insert(0, column, value)
            frames.append(frame)
        if not frames:
            empty_result: pd.DataFrame = pd.DataFrame(
                columns=[
                    *self._group_columns,
                    "metric",
                    "value",
                    "formula",
                    "interpretation",
                    "n_observations",
                    "optimization_direction",
                    "expected_range",
                ]
            )
            return empty_result
        result: pd.DataFrame = pd.concat(frames, ignore_index=True)
        return result

    @log_call
    def __getitem__(self, group_key: tuple[Any, ...]) -> MetricCollection:
        return self._groups[group_key]

    @log_call
    def __iter__(self) -> Iterator[tuple[Any, ...]]:
        return iter(self._groups)

    @log_call
    def __len__(self) -> int:
        length: int = len(self._groups)
        return length


@dataclass(frozen=True)
class MetricsEvaluation:
    overall: MetricCollection
    grouped: GroupedMetricCollections


class _BaseMetrics:
    metric_definitions: tuple[MetricDefinition, ...]
    required_columns: tuple[str, ...]

    @log_call
    def run(
        self,
        data: pd.DataFrame,
        group_cols: list[str] | None = None,
    ) -> MetricsEvaluation:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")

        missing_columns: set[str] = set(self.required_columns).difference(data.columns)
        if missing_columns:
            raise ValueError(
                f"Object 'data' is missing required columns: {sorted(missing_columns)}"
            )

        if group_cols is not None:
            missing_group_columns = set(group_cols).difference(data.columns)
            if missing_group_columns:
                raise ValueError(
                    "Object 'data' is missing group columns: "
                    f"{sorted(missing_group_columns)}"
                )
            if not group_cols:
                raise ValueError("Object 'group_cols' must contain at least one column")

        for column in self.required_columns:
            if not pd.api.types.is_numeric_dtype(data[column]):
                raise TypeError(f"Object '{column}' must contain numeric values")
            non_null_values = data.loc[data[column].notna(), column].to_numpy()
            if not np.all(np.isfinite(non_null_values)):
                raise ValueError(f"Object '{column}' must contain only finite values")

        if "weight" in data.columns:
            if not pd.api.types.is_numeric_dtype(data["weight"]):
                raise TypeError("Object 'weight' must contain numeric values")
            valid_weights = data.loc[data["weight"].notna(), "weight"].to_numpy()
            if not np.all(np.isfinite(valid_weights)):
                raise ValueError("Object 'weight' must contain only finite values")
            if np.any(valid_weights < 0):
                raise ValueError(
                    "Object 'weight' must contain only non-negative values"
                )

        valid_data = data.loc[
            data[list(self.required_columns)].notna().all(axis=1)
        ].reset_index(drop=True)
        actual = valid_data["actual"].to_numpy(dtype=float)
        predicted = valid_data["predicted"].to_numpy(dtype=float)
        weights: np.ndarray | None = (
            valid_data["weight"].to_numpy(dtype=float)
            if "weight" in valid_data.columns
            else None
        )

        overall = self._calculate(actual, predicted, weights)
        grouped: dict[tuple[Any, ...], MetricCollection] = {}
        if group_cols is not None:
            for group_key, group_data in valid_data.groupby(
                group_cols,
                dropna=False,
                sort=False,
            ):
                group_result = self._calculate(
                    group_data["actual"].to_numpy(dtype=float),
                    group_data["predicted"].to_numpy(dtype=float),
                    (
                        group_data["weight"].to_numpy(dtype=float)
                        if "weight" in group_data.columns
                        else None
                    ),
                )
                grouped[group_key] = group_result
        grouped_results = GroupedMetricCollections(grouped, group_cols or [])
        evaluation = MetricsEvaluation(overall=overall, grouped=grouped_results)
        return evaluation

    @log_call
    def _calculate(
        self,
        actual: np.ndarray,
        predicted: np.ndarray,
        weights: np.ndarray | None = None,
    ) -> MetricCollection:
        observations: int = len(actual)
        metrics: dict[str, MetricResult] = {}
        for definition in self.metric_definitions:
            metric_value: float = float("nan")
            if observations > 0:
                if definition.uses_weight:
                    metric_value = definition.function(actual, predicted, weights)
                else:
                    metric_value = definition.function(actual, predicted)
            metrics[definition.name] = MetricResult(
                name=definition.name,
                value=metric_value,
                formula=definition.formula,
                interpretation=definition.interpretation,
                n_observations=observations,
                optimization_direction=definition.optimization_direction,
                expected_range=definition.expected_range,
            )
        result = MetricCollection(metrics)
        return result
