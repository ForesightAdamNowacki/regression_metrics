import logging

import numpy as np
import pandas as pd

from metrics import PointRegressionMetrics, setup_logging
from metrics.display_settings import setup_display

setup_logging()
setup_display()

logger = logging.getLogger(__name__)

size: int = 1_000
generator = np.random.default_rng(42)
actual = generator.uniform(50, 150, size=size)
predicted = actual + generator.normal(0, 10, size=size)

data = pd.DataFrame(
    {
        "actual": actual,
        "predicted": predicted,
        "weight": generator.uniform(1, 100, size=size),
        "segment": generator.choice(["a", "b", "c", "d"], size=size),
    }
)

evaluation = PointRegressionMetrics().run(data, group_cols=["segment"])

logger.info("Selected metrics accessed by name:")
for definition in PointRegressionMetrics.metric_definitions:
    metric_name = definition.name
    metric = evaluation.overall[metric_name]
    logger.info(
        f"{metric.name}: value={metric.value:.4f}, "
        f"direction={metric.optimization_direction}"
    )

logger.info("Direct property access:")
logger.info(f"{evaluation.overall.mean_absolute_error}")
logger.info(f"{evaluation.overall.root_mean_squared_error}")
logger.info(f"{evaluation.overall.r_squared}")
logger.info(f"{evaluation.overall.median_absolute_deviation}")

logger.info(f"All metrics as a DataFrame:\n{evaluation.overall.all}")

logger.info("MAE for segment 'a':")
logger.info(f"{evaluation.grouped[('a',)].mean_absolute_error}")

logger.info(f"All grouped metrics:\n{evaluation.grouped.all}")
