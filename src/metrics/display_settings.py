import numpy as np
import pandas as pd


def setup_display() -> None:
    pd.set_option("display.max_columns", None)
    pd.set_option("display.expand_frame_repr", False)
    pd.set_option("display.max_rows", 40)
    pd.set_option("display.precision", 6)
    pd.set_option("display.width", 10000)
    pd.set_option("display.max_colwidth", None)
    pd.set_option("future.no_silent_downcasting", True)
    np.set_printoptions(precision=6, suppress=True)
    np.random.seed(42)
