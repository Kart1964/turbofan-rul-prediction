"""Load and prepare the NASA C-MAPSS turbofan engine dataset (FD001).

Each engine starts healthy, wears out, and finally fails. For every cycle we
know 3 operating settings and 21 sensor readings. The goal is to predict the
Remaining Useful Life (RUL): how many cycles are left before failure.
"""
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE_URL = ("https://raw.githubusercontent.com/schwxd/LSTM-Keras-CMAPSS/"
            "master/C-MAPSS-Data/")
FILES = ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"]

COLS = (["unit", "cycle", "set1", "set2", "set3"]
        + [f"s{i}" for i in range(1, 22)])
# Sensors that never change in FD001 carry no information -> dropped.
SENSORS = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12",
           "s13", "s14", "s15", "s17", "s20", "s21"]
RUL_CAP = 125      # early in life the engine is "healthy": RUL is capped
WINDOW = 30        # the model looks at the last 30 cycles


def download():
    """Fetch the three data files if they are not already in data/."""
    DATA_DIR.mkdir(exist_ok=True)
    for f in FILES:
        path = DATA_DIR / f
        if not path.exists():
            print("downloading", f)
            urllib.request.urlretrieve(BASE_URL + f, path)


def load():
    download()
    read = lambda f: pd.read_csv(DATA_DIR / f, sep=r"\s+", header=None,
                                 names=COLS)
    train, test = read(FILES[0]), read(FILES[1])
    true_rul = pd.read_csv(DATA_DIR / FILES[2], header=None)[0].values

    # Training label: cycles until this engine's last cycle (its failure)
    last = train.groupby("unit")["cycle"].transform("max")
    train["RUL"] = (last - train["cycle"]).clip(upper=RUL_CAP)

    # Scale every sensor to [0, 1] using training statistics only
    lo, hi = train[SENSORS].min(), train[SENSORS].max()
    train[SENSORS] = (train[SENSORS] - lo) / (hi - lo)
    test[SENSORS] = (test[SENSORS] - lo) / (hi - lo)
    return train, test, true_rul


def make_windows(train):
    """Cut every engine history into sliding windows of WINDOW cycles."""
    X, y = [], []
    for _, g in train.groupby("unit"):
        a, r = g[SENSORS].values, g["RUL"].values
        for end in range(WINDOW, len(g) + 1):
            X.append(a[end - WINDOW:end])
            y.append(r[end - 1])
    return np.array(X, np.float32), np.array(y, np.float32)


def last_windows(test):
    """For each test engine keep only its last WINDOW cycles (padded)."""
    X = []
    for _, g in test.groupby("unit"):
        a = g[SENSORS].values
        if len(a) < WINDOW:
            a = np.vstack([np.repeat(a[:1], WINDOW - len(a), 0), a])
        X.append(a[-WINDOW:])
    return np.array(X, np.float32)
