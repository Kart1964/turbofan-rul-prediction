"""Train and compare two models that predict Remaining Useful Life (RUL).

1. Random Forest  - classic machine learning baseline on summary features
2. 1D CNN         - small neural network (PyTorch) reading the raw window

Run:  python train.py
"""
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor

from data_prep import (load, make_windows, last_windows, SENSORS, RUL_CAP)

torch.manual_seed(0)
np.random.seed(0)


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def nasa_score(y, p):
    """Official C-MAPSS score: late predictions are punished more."""
    d = p - y
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1,
                                 np.exp(d / 10) - 1)))


def features(X):
    """Summary of each window: last value, mean, and trend (slope)."""
    t = np.arange(X.shape[1]) - (X.shape[1] - 1) / 2
    slope = (X * t[None, :, None]).sum(1) / (t ** 2).sum()
    return np.hstack([X[:, -1], X.mean(1), slope])


class CNN(nn.Module):
    def __init__(self, n_sensors):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_sensors, 32, 5, padding=2), nn.ReLU(),
            nn.Conv1d(32, 32, 5, padding=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):                 # x: (batch, time, sensors)
        return self.net(x.transpose(1, 2)).squeeze(1)


def train_cnn(X, y, epochs=30):
    model = CNN(X.shape[2])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Xt, yt = torch.tensor(X), torch.tensor(y) / RUL_CAP
    losses = []
    for ep in range(epochs):
        perm = torch.randperm(len(Xt))
        total = 0.0
        for i in range(0, len(Xt), 256):
            idx = perm[i:i + 256]
            loss = nn.functional.mse_loss(model(Xt[idx]), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(idx)
        losses.append(total / len(Xt))
        if ep % 5 == 0 or ep == epochs - 1:
            print(f"  epoch {ep:2d}  loss {losses[-1]:.4f}")
    return model, losses


def main():
    train, test, true_rul = load()
    X, y = make_windows(train)
    Xtest = last_windows(test)
    y_true = np.minimum(true_rul, RUL_CAP)
    print(f"{len(X)} training windows, {len(Xtest)} test engines")

    print("Random Forest ...")
    rf = RandomForestRegressor(200, min_samples_leaf=5, n_jobs=-1,
                               random_state=0).fit(features(X), y)
    p_rf = rf.predict(features(Xtest))

    print("1D CNN ...")
    cnn, losses = train_cnn(X, y)
    with torch.no_grad():
        p_cnn = cnn(torch.tensor(Xtest)).numpy() * RUL_CAP

    # Save the trained network so it can be reused without retraining
    # half precision (float16) keeps the file small; accuracy is unchanged
    torch.save({k: v.half() for k, v in cnn.state_dict().items()},
               "cnn_model.pt")
    print("saved cnn_model.pt")

    print(f"\n{'Model':15s} {'RMSE':>7s} {'Score':>9s}")
    for name, p in [("Random Forest", p_rf), ("1D CNN", p_cnn)]:
        print(f"{name:15s} {rmse(y_true, p):7.2f} {nasa_score(y_true, p):9.0f}")

    # ---- figures -------------------------------------------------------
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for u in [1, 2, 3]:
        g = train[train.unit == u]
        ax[0, 0].plot(g.cycle, g["s11"], label=f"engine {u}")
    ax[0, 0].set(title="Sensor s11 drifts as the engine wears",
                 xlabel="cycle", ylabel="scaled value"); ax[0, 0].legend()

    ax[0, 1].plot(losses)
    ax[0, 1].set(title="CNN training loss", xlabel="epoch", ylabel="MSE")

    order = np.argsort(y_true)
    ax[1, 0].plot(y_true[order], "k-", label="true RUL")
    ax[1, 0].plot(p_rf[order], ".", label="Random Forest")
    ax[1, 0].plot(p_cnn[order], ".", label="1D CNN")
    ax[1, 0].set(title="Test engines sorted by true RUL",
                 xlabel="engine (sorted)", ylabel="RUL (cycles)")
    ax[1, 0].legend()

    imp = rf.feature_importances_[:len(SENSORS)] \
        + rf.feature_importances_[len(SENSORS):2 * len(SENSORS)] \
        + rf.feature_importances_[2 * len(SENSORS):]
    ax[1, 1].barh(SENSORS, imp)
    ax[1, 1].set(title="Which sensors matter (Random Forest)",
                 xlabel="importance")
    plt.tight_layout()
    import os; os.makedirs("results", exist_ok=True)
    plt.savefig("results/results.png", dpi=120)
    print("saved results/results.png")


if __name__ == "__main__":
    main()
