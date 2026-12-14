# ML Metrics

Biblioteka do obliczania metryk modeli regresji punktowej.

## Użycie

```python
import pandas as pd

from metrics import PointRegressionMetrics

data = pd.DataFrame(
    {
        "actual": [100.0, 120.0, 80.0],
        "predicted": [110.0, 115.0, 70.0],
    }
)

evaluation = PointRegressionMetrics().run(data)

print(evaluation.overall.mean_absolute_error)
print(evaluation.overall.root_mean_squared_error)
print(evaluation.overall.all)
```

Wymagane są numeryczne, skończone wartości w kolumnach `actual` i `predicted`.
Opcjonalna kolumna `weight` służy metrykom ważonym. Parametr `group_cols`
umożliwia obliczenie wyników osobno dla grup.

## Rozwój

```powershell
uv sync
uv run ruff check .
uv run ruff format --check .
uv run mypy src examples
uv run python examples\point_regression.py
uv build
```
