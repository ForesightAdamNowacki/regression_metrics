from __future__ import annotations

from functools import wraps
from typing import Any

import numpy as np
import pandas as pd

from metrics.core import MetricDefinition, MetricFunction
from metrics.logging_config import log_call


def regression_metric(function: MetricFunction) -> MetricFunction:
    @wraps(function)
    def wrapped(
        actual: np.ndarray,
        predicted: np.ndarray,
        *args: Any,
        **kwargs: Any,
    ) -> float:
        return function(
            np.asarray(actual, dtype=float),
            np.asarray(predicted, dtype=float),
            *args,
            **kwargs,
        )

    return log_call(wrapped)


@regression_metric
def get_mean_absolute_error(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    value = float(np.mean(np.abs(predicted - actual)))
    return value


@regression_metric
def get_mean_squared_error(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    value = float(np.mean((predicted - actual) ** 2))
    return value


@regression_metric
def get_root_mean_squared_error(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    value = float(np.sqrt(np.mean((predicted - actual) ** 2)))
    return value


@regression_metric
def get_sum_squared_errors(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    value = float(np.sum((predicted - actual) ** 2))
    return value


@regression_metric
def get_sum_absolute_errors(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    value = float(np.sum(np.abs(predicted - actual)))
    return value


@regression_metric
def get_explained_variance(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    actual_variance = float(np.var(actual))
    if actual_variance == 0:
        value = float("nan")
        return value

    residual_variance = float(np.var(actual - predicted))
    value = float(1 - residual_variance / actual_variance)
    return value


@regression_metric
def get_max_error(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    value = float(np.max(np.abs(actual - predicted)))
    return value


@regression_metric
def get_mean_squared_log_error(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    if np.any(actual < 0) or np.any(predicted < 0):
        value = float("nan")
        return value

    value = float(np.mean((np.log1p(actual) - np.log1p(predicted)) ** 2))
    return value


@regression_metric
def get_root_mean_squared_log_error(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    if np.any(actual < 0) or np.any(predicted < 0):
        value = float("nan")
        return value

    value = float(np.sqrt(np.mean((np.log1p(actual) - np.log1p(predicted)) ** 2)))
    return value


@regression_metric
def get_d2_absolute_error_score(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    numerator = float(np.sum(np.abs(actual - predicted)))
    denominator = float(np.sum(np.abs(actual - np.median(actual))))
    value = float(1 - numerator / denominator) if denominator else float("nan")
    return value


@regression_metric
def get_d2_tweedie_score(
    actual: np.ndarray,
    predicted: np.ndarray,
    power: float = 0.0,
) -> float:
    def tweedie_deviance(
        values: np.ndarray,
        forecasts: np.ndarray,
    ) -> float:
        if 0 < power < 1:
            return float("nan")

        if power == 0:
            value = float(np.mean((forecasts - values) ** 2))
            return value

        if power < 0:
            if np.any(forecasts <= 0):
                return float("nan")

            terms = (
                np.maximum(values, 0) ** (2 - power) / ((1 - power) * (2 - power))
                - values * forecasts ** (1 - power) / (1 - power)
                + forecasts ** (2 - power) / (2 - power)
            )
            return float(2 * np.mean(terms))

        if power == 1:
            if np.any(values < 0) or np.any(forecasts <= 0):
                value = float("nan")
                return value

            positive = values > 0
            terms = forecasts.copy().astype(float)
            terms[positive] = (
                values[positive] * np.log(values[positive] / forecasts[positive])
                - values[positive]
                + forecasts[positive]
            )
            value = float(2 * np.mean(terms))
            return value

        if power == 2:
            if np.any(values <= 0) or np.any(forecasts <= 0):
                value = float("nan")
                return value
            value = float(
                2
                * np.mean((values - forecasts) / forecasts - np.log(values / forecasts))
            )
            return value

        if power >= 2 and (np.any(values <= 0) or np.any(forecasts <= 0)):
            value = float("nan")
            return value

        if 1 < power < 2 and (np.any(values < 0) or np.any(forecasts <= 0)):
            value = float("nan")
            return value

        terms = (
            values ** (2 - power) / ((1 - power) * (2 - power))
            - values * forecasts ** (1 - power) / (1 - power)
            + forecasts ** (2 - power) / (2 - power)
        )
        value = float(2 * np.mean(terms))
        return value

    numerator = tweedie_deviance(actual, predicted)
    baseline = np.full(actual.shape, np.mean(actual), dtype=float)
    denominator = tweedie_deviance(actual, baseline)
    if not np.isfinite(numerator) or not denominator:
        value = float("nan")
        return value

    value = float(1 - numerator / denominator)
    return value


@regression_metric
def get_r_squared(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    residual_sum_of_squares = float(np.sum((actual - predicted) ** 2))
    total_sum_of_squares = float(np.sum((actual - np.mean(actual)) ** 2))
    value = (
        float(1 - residual_sum_of_squares / total_sum_of_squares)
        if total_sum_of_squares
        else float("nan")
    )
    return value


@regression_metric
def get_median_absolute_error(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    value = float(np.median(np.abs(predicted - actual)))
    return value


@regression_metric
def get_median_absolute_deviation(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    errors = predicted - actual
    value = float(np.median(np.abs(errors - np.median(errors))))
    return value


@regression_metric
def get_mean_absolute_deviation_of_residuals(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    residuals = predicted - actual
    value = float(np.mean(np.abs(residuals - np.mean(residuals))))
    return value


@regression_metric
def get_mean_bias_error(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    value = float(np.mean(predicted - actual))
    return value


def _non_zero_actual_values(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mask = actual != 0
    value = actual[mask], predicted[mask]
    return value


@regression_metric
def get_mean_absolute_percentage_error(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    actual_non_zero, predicted_non_zero = _non_zero_actual_values(actual, predicted)
    value = float("nan")
    if len(actual_non_zero) > 0:
        value = float(
            np.mean(np.abs((actual_non_zero - predicted_non_zero) / actual_non_zero))
            * 100
        )
    return value


@regression_metric
def get_symmetric_mean_absolute_percentage_error(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    denominator = np.abs(actual) + np.abs(predicted)
    mask = denominator != 0
    value = float("nan")
    if np.any(mask):
        value = float(
            np.mean(2 * np.abs(actual[mask] - predicted[mask]) / denominator[mask])
            * 100
        )
    return value


@regression_metric
def get_weighted_absolute_percentage_error(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    denominator = np.sum(np.abs(actual))
    value = float("nan")
    if denominator != 0:
        value = float(np.sum(np.abs(actual - predicted)) / denominator * 100)
    return value


@regression_metric
def get_weighted_mean_absolute_percentage_error(
    actual: np.ndarray,
    predicted: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    if weights is None:
        return float("nan")

    valid_mask: np.ndarray = (
        (actual != 0) & pd.notna(actual) & pd.notna(predicted) & pd.notna(weights)
    )
    if not np.any(valid_mask):
        return float("nan")

    valid_actual: np.ndarray = actual[valid_mask]
    valid_predicted: np.ndarray = predicted[valid_mask]
    valid_weights: np.ndarray = weights[valid_mask]
    if np.any(valid_weights < 0):
        raise ValueError("Object 'weight' must contain only non-negative values")

    weight_denominator: float = float(np.sum(valid_weights))
    if weight_denominator == 0:
        return float("nan")

    value = float(
        np.sum(valid_weights * np.abs((valid_actual - valid_predicted) / valid_actual))
        / weight_denominator
        * 100
    )
    return value


@regression_metric
def get_mean_percentage_error(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    actual_non_zero, predicted_non_zero = _non_zero_actual_values(actual, predicted)
    value = float("nan")
    if len(actual_non_zero) > 0:
        value = float(
            np.mean((predicted_non_zero - actual_non_zero) / actual_non_zero) * 100
        )
    return value


@regression_metric
def get_mean_absolute_relative_error(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    actual_non_zero, predicted_non_zero = _non_zero_actual_values(actual, predicted)
    if not len(actual_non_zero):
        value = float("nan")
        return value

    value = float(
        np.mean(np.abs(predicted_non_zero - actual_non_zero) / np.abs(actual_non_zero))
    )
    return value


@regression_metric
def get_mean_relative_error(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    actual_non_zero, predicted_non_zero = _non_zero_actual_values(actual, predicted)
    if not len(actual_non_zero):
        value = float("nan")
        return value

    value = float(np.mean((predicted_non_zero - actual_non_zero) / actual_non_zero))
    return value


@regression_metric
def get_root_mean_squared_percentage_error(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    actual_non_zero, predicted_non_zero = _non_zero_actual_values(actual, predicted)
    if not len(actual_non_zero):
        value = float("nan")
        return value

    relative_errors = (predicted_non_zero - actual_non_zero) / actual_non_zero
    value = float(np.sqrt(np.mean(relative_errors**2)) * 100)
    return value


@regression_metric
def get_root_mean_squared_relative_error(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    actual_non_zero, predicted_non_zero = _non_zero_actual_values(actual, predicted)
    if not len(actual_non_zero):
        value = float("nan")
        return value

    relative_errors = (predicted_non_zero - actual_non_zero) / actual_non_zero
    value = float(np.sqrt(np.mean(relative_errors**2)))
    return value


def _actual_range(actual: np.ndarray) -> float:
    value = float(np.max(actual) - np.min(actual))
    return value


@regression_metric
def get_normalized_mean_absolute_error(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    denominator = _actual_range(actual)
    value = (
        float(np.mean(np.abs(predicted - actual)) / denominator)
        if denominator
        else float("nan")
    )
    return value


@regression_metric
def get_normalized_root_mean_squared_error(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    denominator = _actual_range(actual)
    value = (
        float(np.sqrt(np.mean((predicted - actual) ** 2)) / denominator)
        if denominator
        else float("nan")
    )
    return value


@regression_metric
def get_normalized_mean_squared_error(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    denominator = float(np.var(actual))
    value = (
        float(np.mean((predicted - actual) ** 2) / denominator)
        if denominator
        else float("nan")
    )
    return value


@regression_metric
def get_relative_absolute_error(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    denominator = float(np.sum(np.abs(actual - np.mean(actual))))
    value = (
        float(np.sum(np.abs(predicted - actual)) / denominator)
        if denominator
        else float("nan")
    )
    return value


@regression_metric
def get_relative_root_mean_squared_error(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    denominator = float(np.sum((actual - np.mean(actual)) ** 2))
    relative_squared_error = (
        float(np.sum((predicted - actual) ** 2) / denominator)
        if denominator
        else float("nan")
    )
    value = (
        float(np.sqrt(relative_squared_error))
        if relative_squared_error >= 0
        else float("nan")
    )
    return value


@regression_metric
def get_mean_arctangent_absolute_percentage_error(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    value = float(np.mean(np.arctan2(np.abs(predicted - actual), np.abs(actual))))
    return value


@regression_metric
def get_symmetric_mean_absolute_relative_error(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    denominator = np.abs(actual) + np.abs(predicted)
    valid = denominator != 0
    value = (
        float(
            np.mean(2 * np.abs(actual[valid] - predicted[valid]) / denominator[valid])
        )
        if np.any(valid)
        else float("nan")
    )
    return value


@regression_metric
def get_volume_weighted_mean_absolute_percentage_error(
    actual: np.ndarray,
    predicted: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    if weights is None:
        value = float("nan")
        return value

    valid = (actual != 0) & pd.notna(actual) & pd.notna(predicted) & pd.notna(weights)
    if not np.any(valid):
        value = float("nan")
        return value

    valid_weights = weights[valid]
    if np.any(valid_weights < 0):
        raise ValueError("Object 'weight' must contain only non-negative values")

    denominator = float(np.sum(valid_weights))
    if denominator == 0:
        value = float("nan")
        return value

    value = float(
        np.sum(
            valid_weights * np.abs((predicted[valid] - actual[valid]) / actual[valid])
        )
        / denominator
        * 100
    )
    return value


@regression_metric
def get_forecast_bias(actual: np.ndarray, predicted: np.ndarray) -> float:
    denominator = np.sum(actual)
    value = float("nan")
    if denominator != 0:
        value = float(np.sum(predicted - actual) / denominator * 100)
    return value


@regression_metric
def get_tracking_signal(actual: np.ndarray, predicted: np.ndarray) -> float:
    mad = np.mean(np.abs(predicted - actual))
    value = float("nan")
    if mad != 0:
        value = float(np.sum(predicted - actual) / mad)
    return value


@regression_metric
def get_kling_gupta_efficiency(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    actual_std = float(np.std(actual))
    actual_mean = float(np.mean(actual))
    if actual_std == 0 or actual_mean == 0:
        value = float("nan")
        return value

    correlation = float(np.corrcoef(actual, predicted)[0, 1])
    variability_ratio = float(np.std(predicted) / actual_std)
    bias_ratio = float(np.mean(predicted) / actual_mean)
    if not np.isfinite(correlation):
        value = float("nan")
        return value

    value = float(
        1
        - np.sqrt(
            (correlation - 1) ** 2
            + (variability_ratio - 1) ** 2
            + (bias_ratio - 1) ** 2
        )
    )
    return value


@regression_metric
def get_index_of_agreement(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    actual_mean = float(np.mean(actual))
    denominator = float(
        np.sum((np.abs(predicted - actual_mean) + np.abs(actual - actual_mean)) ** 2)
    )
    value = (
        float(1 - np.sum((predicted - actual) ** 2) / denominator)
        if denominator
        else float("nan")
    )
    return value


@regression_metric
def get_modified_index_of_agreement(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    actual_mean = float(np.mean(actual))
    denominator = float(
        np.sum(np.abs(predicted - actual_mean) + np.abs(actual - actual_mean))
    )
    value = (
        float(1 - np.sum(np.abs(predicted - actual)) / denominator)
        if denominator
        else float("nan")
    )
    return value


@regression_metric
def get_legates_mccabe_efficiency(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    denominator = float(np.sum(np.abs(actual - np.mean(actual))))
    relative_absolute_error = (
        float(np.sum(np.abs(predicted - actual)) / denominator)
        if denominator
        else float("nan")
    )
    value = (
        float(1 - relative_absolute_error)
        if np.isfinite(relative_absolute_error)
        else float("nan")
    )
    return value


@regression_metric
def get_theil_u1(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    denominator = float(np.sqrt(np.mean(actual**2)) + np.sqrt(np.mean(predicted**2)))
    value = (
        float(np.sqrt(np.mean((predicted - actual) ** 2)) / denominator)
        if denominator
        else float("nan")
    )
    return value


@regression_metric
def get_theil_u2(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    if len(actual) < 2 or np.any(actual[:-1] == 0):
        value = float("nan")
        return value

    model_relative_errors = (predicted[1:] - actual[1:]) / actual[:-1]
    naive_relative_errors = (actual[1:] - actual[:-1]) / actual[:-1]
    model_rmse = float(np.sqrt(np.mean(model_relative_errors**2)))
    naive_rmse = float(np.sqrt(np.mean(naive_relative_errors**2)))
    value = float(model_rmse / naive_rmse) if naive_rmse else float("nan")
    return value


@regression_metric
def get_forecast_skill_score(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    if len(actual) < 2:
        value = float("nan")
        return value

    model_mse = float(np.mean((predicted[1:] - actual[1:]) ** 2))
    naive_mse = float(np.mean((actual[:-1] - actual[1:]) ** 2))
    value = float(1 - model_mse / naive_mse) if naive_mse else float("nan")
    return value


@regression_metric
def get_mean_poisson_deviance(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    if np.any(actual < 0) or np.any(predicted <= 0):
        value = float("nan")
        return value

    positive = actual > 0
    terms = predicted.copy().astype(float)
    terms[positive] = (
        actual[positive] * np.log(actual[positive] / predicted[positive])
        - actual[positive]
        + predicted[positive]
    )
    value = float(2 * np.mean(terms))
    return value


@regression_metric
def get_mean_gamma_deviance(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    if np.any(actual <= 0) or np.any(predicted <= 0):
        value = float("nan")
        return value

    ratio = actual / predicted
    value = float(2 * np.mean((actual - predicted) / predicted - np.log(ratio)))
    return value


@regression_metric
def get_tweedie_loss(
    actual: np.ndarray,
    predicted: np.ndarray,
    power: float = 1.5,
) -> float:
    if 0 < power < 1:
        return float("nan")

    if power == 0:
        value = float(np.mean((predicted - actual) ** 2))
        return value

    if power < 0:
        if np.any(predicted <= 0):
            return float("nan")

        terms = (
            np.maximum(actual, 0) ** (2 - power) / ((1 - power) * (2 - power))
            - actual * predicted ** (1 - power) / (1 - power)
            + predicted ** (2 - power) / (2 - power)
        )
        return float(2 * np.mean(terms))

    if power == 1:
        if np.any(actual < 0) or np.any(predicted <= 0):
            value = float("nan")
            return value

        positive = actual > 0
        terms = predicted.copy().astype(float)
        terms[positive] = (
            actual[positive] * np.log(actual[positive] / predicted[positive])
            - actual[positive]
            + predicted[positive]
        )
        value = float(2 * np.mean(terms))
        return value

    if power == 2:
        if np.any(actual <= 0) or np.any(predicted <= 0):
            value = float("nan")
            return value

        ratio = actual / predicted
        value = float(2 * np.mean((actual - predicted) / predicted - np.log(ratio)))
        return value

    if power >= 2 and (np.any(actual <= 0) or np.any(predicted <= 0)):
        value = float("nan")
        return value

    if 1 < power < 2 and (np.any(actual < 0) or np.any(predicted <= 0)):
        value = float("nan")
        return value

    terms = (
        actual ** (2 - power) / ((1 - power) * (2 - power))
        - actual * predicted ** (1 - power) / (1 - power)
        + predicted ** (2 - power) / (2 - power)
    )
    value = float(2 * np.mean(terms))
    return value


@regression_metric
def get_negative_log_likelihood(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    residuals = actual - predicted
    variance = float(np.mean(residuals**2))
    if variance <= 0:
        value = float("nan")
        return value

    value = float(0.5 * len(actual) * (np.log(2 * np.pi * variance) + 1))
    return value


@regression_metric
def get_null_deviance(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    value = float(np.sum((actual - np.mean(actual)) ** 2))
    return value


@regression_metric
def get_pearson_chi_square(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    if np.any(predicted <= 0):
        value = float("nan")
        return value

    value = float(np.sum((actual - predicted) ** 2 / predicted))
    return value


@regression_metric
def get_huber_loss(
    actual: np.ndarray,
    predicted: np.ndarray,
    delta: float = 1.0,
) -> float:
    if delta <= 0:
        raise ValueError("Object 'delta' must be greater than zero")

    absolute_errors = np.abs(predicted - actual)
    losses = np.where(
        absolute_errors <= delta,
        0.5 * absolute_errors**2,
        delta * (absolute_errors - 0.5 * delta),
    )
    value = float(np.mean(losses))
    return value


@regression_metric
def get_log_cosh_loss(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    errors = predicted - actual
    value = float(np.mean(np.logaddexp(errors, -errors) - np.log(2)))
    return value


@regression_metric
def get_fair_loss(
    actual: np.ndarray,
    predicted: np.ndarray,
    scale: float = 1.0,
) -> float:
    if scale <= 0:
        raise ValueError("Object 'scale' must be greater than zero")

    scaled_errors = np.abs(predicted - actual) / scale
    value = float(np.mean(scale**2 * (scaled_errors - np.log1p(scaled_errors))))
    return value


@regression_metric
def get_pseudo_huber_loss(
    actual: np.ndarray,
    predicted: np.ndarray,
    delta: float = 1.0,
) -> float:
    if delta <= 0:
        raise ValueError("Object 'delta' must be greater than zero")

    scaled_errors = (predicted - actual) / delta
    value = float(np.mean(delta**2 * (np.sqrt(1 + scaled_errors**2) - 1)))
    return value


@regression_metric
def get_cauchy_loss(
    actual: np.ndarray,
    predicted: np.ndarray,
    scale: float = 1.0,
) -> float:
    if scale <= 0:
        raise ValueError("Object 'scale' must be greater than zero")

    scaled_errors = (predicted - actual) / scale
    value = float(np.mean(0.5 * scale**2 * np.log1p(scaled_errors**2)))
    return value


@regression_metric
def get_gaussian_log_likelihood(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    residuals = actual - predicted
    variance = float(np.mean(residuals**2))

    if variance <= 0:
        value = float("nan")
        return value

    value = float(-0.5 * len(actual) * (np.log(2 * np.pi * variance) + 1))
    return value


POINT_REGRESSION_METRICS: tuple[MetricDefinition, ...] = (
    MetricDefinition(
        name="mean_absolute_error",
        function=get_mean_absolute_error,
        formula="MAE = (1 / n) * sum(|prediction_i - actual_i|)",
        interpretation="Average absolute prediction error in target units; use for typical accuracy; lower is better; scale-dependent.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="mean_squared_error",
        function=get_mean_squared_error,
        formula="MSE = (1 / n) * sum((prediction_i - actual_i)^2)",
        interpretation="Average squared prediction error; use when large errors matter more; lower is better; scale-dependent.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="root_mean_squared_error",
        function=get_root_mean_squared_error,
        formula="RMSE = sqrt(MSE)",
        interpretation="Typical squared-error magnitude in target units; use when large errors matter; lower is better; scale-dependent.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="explained_variance",
        function=get_explained_variance,
        formula="Explained variance = 1 - Var(actual - prediction) / Var(actual)",
        interpretation="Fraction of target variance left after residual bias removal; use for variance fit; higher is better; bias is not penalized.",
        optimization_direction="maximize",
        expected_range=(float("-inf"), 1.0),
    ),
    MetricDefinition(
        name="max_error",
        function=get_max_error,
        formula="Max error = max(|actual_i - prediction_i|)",
        interpretation="Largest absolute prediction error; use to monitor worst-case misses; lower is better; sensitive to outliers.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="mean_squared_log_error",
        function=get_mean_squared_log_error,
        formula="MSLE = mean((log(1 + actual_i) - log(1 + prediction_i))^2)",
        interpretation="Average squared log-scale error; use for relative accuracy on non-negative values; lower is better; underprediction is weighted more.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="root_mean_squared_log_error",
        function=get_root_mean_squared_log_error,
        formula="RMSLE = sqrt(MSLE)",
        interpretation="Root mean squared log-scale error; use for relative accuracy on non-negative values; lower is better.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="r_squared",
        function=get_r_squared,
        formula="R^2 = 1 - sum((actual_i - prediction_i)^2) / sum((actual_i - mean(actual))^2)",
        interpretation="Fraction of target variance explained; use to compare fit with a mean baseline; higher is better; negative values underperform the baseline.",
        optimization_direction="maximize",
        expected_range=(float("-inf"), 1.0),
    ),
    MetricDefinition(
        name="d2_absolute_error_score",
        function=get_d2_absolute_error_score,
        formula="D2 absolute = 1 - MAE(model) / MAE(median baseline)",
        interpretation="Absolute-error deviance explained versus a median baseline; use for robust model comparison; higher is better; negative values underperform.",
        optimization_direction="maximize",
        expected_range=(float("-inf"), 1.0),
    ),
    MetricDefinition(
        name="d2_tweedie_score",
        function=get_d2_tweedie_score,
        formula="D2 Tweedie(power=0) = R^2",
        interpretation="Tweedie deviance explained at power 0; use as Gaussian fit score; higher is better; equivalent to R-squared here.",
        optimization_direction="maximize",
        expected_range=(float("-inf"), 1.0),
    ),
    MetricDefinition(
        name="median_absolute_error",
        function=get_median_absolute_error,
        formula="MedAE = median(|prediction_i - actual_i|)",
        interpretation="Median absolute prediction error; use for typical accuracy robust to outliers; lower is better; ignores error-tail size.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="median_absolute_deviation",
        function=get_median_absolute_deviation,
        formula="MAD = median(|error_i - median(error)|), where error_i = prediction_i - actual_i",
        interpretation="Median dispersion of residuals around their median; use to assess error consistency; lower is better; not error magnitude.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="mean_absolute_percentage_error",
        function=get_mean_absolute_percentage_error,
        formula="MAPE = (100 / n) * sum(|(actual_i - prediction_i) / actual_i|)",
        interpretation="Mean absolute percentage error; use for scale-free accuracy; lower is better; unstable for small actuals and excludes zeros.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="symmetric_mean_absolute_percentage_error",
        function=get_symmetric_mean_absolute_percentage_error,
        formula="sMAPE = (100 / n) * sum(2 * |actual_i - prediction_i| / (|actual_i| + |prediction_i|))",
        interpretation="Symmetric percentage error; use for scale-free comparison; lower is better; bounded 0-200% and sensitive near zero.",
        optimization_direction="minimize",
        expected_range=(0.0, 200.0),
    ),
    MetricDefinition(
        name="weighted_absolute_percentage_error",
        function=get_weighted_absolute_percentage_error,
        formula="WAPE = 100 * sum(|actual_i - prediction_i|) / sum(|actual_i|)",
        interpretation="Absolute error weighted by total actual volume; use for portfolio accuracy; lower is better; dominated by high-volume observations.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="weighted_mean_absolute_percentage_error",
        function=get_weighted_mean_absolute_percentage_error,
        formula="WMAPE = 100 * sum(weight_i * |(actual_i - prediction_i) / actual_i|) / sum(weight_i)",
        interpretation="Weighted mean percentage error; use when observation weights matter; lower is better; zero actuals need handling.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
        uses_weight=True,
    ),
    MetricDefinition(
        name="mean_percentage_error",
        function=get_mean_percentage_error,
        formula="MPE = (100 / n) * sum((prediction_i - actual_i) / actual_i)",
        interpretation="Mean signed percentage error; use to detect relative bias; zero is ideal, positive means overprediction; excludes zero actuals.",
        optimization_direction="closest_to_zero",
        expected_range=(float("-inf"), float("inf")),
    ),
    MetricDefinition(
        name="forecast_bias",
        function=get_forecast_bias,
        formula="Bias = 100 * sum(prediction_i - actual_i) / sum(actual_i)",
        interpretation="Signed error as a percentage of total actuals; use to detect aggregate bias; zero is ideal, positive means overprediction.",
        optimization_direction="closest_to_zero",
        expected_range=(float("-inf"), float("inf")),
    ),
    MetricDefinition(
        name="tracking_signal",
        function=get_tracking_signal,
        formula="Tracking Signal = cumulative forecast error / mean absolute deviation",
        interpretation="Cumulative error scaled by mean absolute deviation; use to detect persistent bias; near zero is better; large signs indicate direction.",
        optimization_direction="closest_to_zero",
        expected_range=(float("-inf"), float("inf")),
    ),
    MetricDefinition(
        name="mean_absolute_deviation_of_residuals",
        function=get_mean_absolute_deviation_of_residuals,
        formula="Mean residual deviation = mean(|residual - mean(residual)|)",
        interpretation="Mean absolute residual dispersion around its mean; use to assess error consistency; lower is better; does not measure bias.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="sum_squared_errors",
        function=get_sum_squared_errors,
        formula="SSE = sum((prediction - actual)^2)",
        interpretation="Total squared prediction error; use for aggregate fit and large-error sensitivity; lower is better; scale- and sample-size-dependent.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="sum_absolute_errors",
        function=get_sum_absolute_errors,
        formula="SAE = sum(|prediction - actual|)",
        interpretation="Total absolute prediction error; use for aggregate error volume; lower is better; scale- and sample-size-dependent.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="mean_bias_error",
        function=get_mean_bias_error,
        formula="MBE = mean(prediction - actual)",
        interpretation="Mean signed prediction error; use to detect directional bias; zero is ideal, positive means overprediction; scale-dependent.",
        optimization_direction="closest_to_zero",
        expected_range=(float("-inf"), float("inf")),
    ),
    MetricDefinition(
        name="volume_weighted_mean_absolute_percentage_error",
        function=get_volume_weighted_mean_absolute_percentage_error,
        formula="Volume WMAPE = 100 * sum(weight * absolute relative error) / sum(weight)",
        interpretation="Percentage error weighted by supplied volume; use for volume-prioritized accuracy; lower is better; requires meaningful weights.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
        uses_weight=True,
    ),
    MetricDefinition(
        name="mean_absolute_relative_error",
        function=get_mean_absolute_relative_error,
        formula="MARE = mean(|prediction - actual| / |actual|)",
        interpretation="Mean absolute relative error as a ratio; use for scale-free accuracy; lower is better; unstable near zero actuals.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="mean_relative_error",
        function=get_mean_relative_error,
        formula="MRE = mean((prediction - actual) / actual)",
        interpretation="Mean signed relative error; use to detect relative bias; zero is ideal, positive means overprediction; unstable near zero actuals.",
        optimization_direction="closest_to_zero",
        expected_range=(float("-inf"), float("inf")),
    ),
    MetricDefinition(
        name="root_mean_squared_percentage_error",
        function=get_root_mean_squared_percentage_error,
        formula="RMSPE = 100 * sqrt(mean(((prediction - actual) / actual)^2))",
        interpretation="Root mean squared percentage error; use when large relative errors matter; lower is better; excludes zero actuals.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="root_mean_squared_relative_error",
        function=get_root_mean_squared_relative_error,
        formula="RMSRE = sqrt(mean(((prediction - actual) / actual)^2))",
        interpretation="Root mean squared relative error as a ratio; use for scale-free accuracy; lower is better; excludes zero actuals.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="normalized_mean_absolute_error",
        function=get_normalized_mean_absolute_error,
        formula="NMAE = MAE / (max(actual) - min(actual))",
        interpretation="MAE divided by observed target range; use for scale-normalized comparison; lower is better; range-dependent.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="normalized_root_mean_squared_error",
        function=get_normalized_root_mean_squared_error,
        formula="NRMSE = RMSE / (max(actual) - min(actual))",
        interpretation="RMSE divided by observed target range; use for scale-normalized comparison; lower is better; range-dependent.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="normalized_mean_squared_error",
        function=get_normalized_mean_squared_error,
        formula="NMSE = MSE / Var(actual)",
        interpretation="MSE divided by target variance; use for variance-normalized comparison; lower is better; variance-dependent.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="relative_absolute_error",
        function=get_relative_absolute_error,
        formula="RAE = SAE(model) / SAE(mean baseline)",
        interpretation="Model absolute error divided by mean-baseline error; use for baseline comparison; below 1 beats baseline; scale-free.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="relative_root_mean_squared_error",
        function=get_relative_root_mean_squared_error,
        formula="RRMSE = sqrt(RSE)",
        interpretation="Square root of squared error relative to a mean baseline; use for baseline comparison; below 1 is better.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="mean_arctangent_absolute_percentage_error",
        function=get_mean_arctangent_absolute_percentage_error,
        formula="MAAPE = mean(arctan(|(prediction - actual) / actual|))",
        interpretation="Mean arctangent relative error; use for bounded relative accuracy; lower is better; zero actuals remain problematic.",
        optimization_direction="minimize",
        expected_range=(0.0, float(np.pi / 2)),
    ),
    MetricDefinition(
        name="symmetric_mean_absolute_relative_error",
        function=get_symmetric_mean_absolute_relative_error,
        formula="Symmetric MARE = mean(2 * |prediction - actual| / (|actual| + |prediction|))",
        interpretation="Symmetric relative error ratio; use for scale-free comparison; lower is better; bounded 0-2 and sensitive near zero.",
        optimization_direction="minimize",
        expected_range=(0.0, 2.0),
    ),
    MetricDefinition(
        name="kling_gupta_efficiency",
        function=get_kling_gupta_efficiency,
        formula="KGE = 1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2)",
        interpretation="Combines correlation, variability, and bias; use for holistic agreement; higher is better; 1 is ideal.",
        optimization_direction="maximize",
        expected_range=(float("-inf"), 1.0),
    ),
    MetricDefinition(
        name="index_of_agreement",
        function=get_index_of_agreement,
        formula="Willmott d = 1 - SSE / sum((|prediction-mean|+|actual-mean|)^2)",
        interpretation="Willmott agreement index based on squared errors; use for overall agreement; higher is better; 1 is perfect.",
        optimization_direction="maximize",
        expected_range=(0.0, 1.0),
    ),
    MetricDefinition(
        name="modified_index_of_agreement",
        function=get_modified_index_of_agreement,
        formula="Willmott d1 = 1 - SAE / sum(|prediction-mean|+|actual-mean|)",
        interpretation="Willmott agreement index based on absolute errors; use for robust agreement; higher is better; 1 is perfect.",
        optimization_direction="maximize",
        expected_range=(0.0, 1.0),
    ),
    MetricDefinition(
        name="legates_mccabe_efficiency",
        function=get_legates_mccabe_efficiency,
        formula="LME = 1 - SAE / sum(|actual - mean(actual)|)",
        interpretation="Absolute-error efficiency versus a target-mean baseline; use for baseline comparison; higher is better; 1 is perfect.",
        optimization_direction="maximize",
        expected_range=(float("-inf"), 1.0),
    ),
    MetricDefinition(
        name="theil_u1",
        function=get_theil_u1,
        formula="Theil U1 = RMSE / (RMS(actual) + RMS(prediction))",
        interpretation="Normalized inequality coefficient from RMSE; use for scale-free forecast accuracy; lower is better; 0 is perfect.",
        optimization_direction="minimize",
        expected_range=(0.0, 1.0),
    ),
    MetricDefinition(
        name="theil_u2",
        function=get_theil_u2,
        formula="Theil U2 = RMS((prediction_t - actual_t) / actual_(t-1)) / RMS((actual_t - actual_(t-1)) / actual_(t-1))",
        interpretation="Relative-change RMSE versus a no-change forecast; use for ordered forecast comparison; below 1 beats naive; previous actuals must be non-zero.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="forecast_skill_score",
        function=get_forecast_skill_score,
        formula="Skill = 1 - MSE(model) / MSE(lag-1 naive)",
        interpretation="MSE improvement versus a one-step naive forecast; use for ordered forecast skill; higher is better; 0 equals naive.",
        optimization_direction="maximize",
        expected_range=(float("-inf"), 1.0),
    ),
    MetricDefinition(
        name="mean_poisson_deviance",
        function=get_mean_poisson_deviance,
        formula="Mean Poisson deviance",
        interpretation="Mean Poisson deviance; use for non-negative count-like targets; lower is better; predictions must be positive.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="mean_gamma_deviance",
        function=get_mean_gamma_deviance,
        formula="Mean Gamma deviance",
        interpretation="Mean Gamma deviance; use for strictly positive continuous targets; lower is better; targets and predictions must be positive.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="log_likelihood",
        function=get_gaussian_log_likelihood,
        formula="Gaussian log-likelihood with residual variance estimated by MLE",
        interpretation="Gaussian residual log-likelihood; use for probabilistic fit; higher is better; assumes independent Gaussian residuals.",
        optimization_direction="maximize",
        expected_range=(float("-inf"), float("inf")),
    ),
    MetricDefinition(
        name="negative_log_likelihood",
        function=get_negative_log_likelihood,
        formula="NLL = -Gaussian log-likelihood",
        interpretation="Negative Gaussian residual log-likelihood; use as a probabilistic loss; lower is better; assumes independent Gaussian residuals.",
        optimization_direction="minimize",
        expected_range=(float("-inf"), float("inf")),
    ),
    MetricDefinition(
        name="null_deviance",
        function=get_null_deviance,
        formula="Null deviance = sum((actual - mean(actual))^2)",
        interpretation="Squared error of the constant target-mean model; use as a descriptive baseline scale; independent of model predictions.",
        optimization_direction="descriptive",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="pearson_chi_square",
        function=get_pearson_chi_square,
        formula="Pearson chi-square = sum((actual - prediction)^2 / prediction)",
        interpretation="Squared residuals scaled by predicted values; use for relative goodness of fit; lower is better; predictions must be positive.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="huber_loss",
        function=get_huber_loss,
        formula="Huber loss with delta=1",
        interpretation="Quadratic loss for small residuals and linear loss for large ones; use for robust fitting; lower is better; delta is fixed at 1.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="log_cosh_loss",
        function=get_log_cosh_loss,
        formula="Log-cosh = mean(log(cosh(prediction - actual)))",
        interpretation="Smooth robust approximation to absolute error; use for differentiable robust fitting; lower is better; scale-dependent.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="fair_loss",
        function=get_fair_loss,
        formula="Fair loss with scale=1",
        interpretation="Smooth robust loss with reduced influence from large residuals; use for robust fitting; lower is better; scale is fixed at 1.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="pseudo_huber_loss",
        function=get_pseudo_huber_loss,
        formula="Pseudo-Huber loss with delta=1",
        interpretation="Smooth differentiable Huber approximation; use for robust fitting; lower is better; delta is fixed at 1.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="tweedie_loss",
        function=get_tweedie_loss,
        formula="Tweedie loss with power=1.5",
        interpretation="Tweedie loss at power 1.5; use for compound Poisson-Gamma targets; lower is better; requires valid non-negative inputs.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
    MetricDefinition(
        name="cauchy_loss",
        function=get_cauchy_loss,
        formula="Cauchy loss = mean(0.5 * scale^2 * log(1 + (residual / scale)^2))",
        interpretation="Cauchy robust loss that limits large-residual influence; use for outlier-resistant fitting; lower is better; scale is fixed at 1.",
        optimization_direction="minimize",
        expected_range=(0.0, float("inf")),
    ),
)
