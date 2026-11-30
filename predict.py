"""Use the saved, already-trained CNN to predict engine life (no training).

Run:  python predict.py
"""
import numpy as np
import torch

from data_prep import load, last_windows, RUL_CAP
from train import CNN, rmse

_, test, true_rul = load()
X = last_windows(test)

model = CNN(X.shape[2])
weights = torch.load("cnn_model.pt")
model.load_state_dict({k: v.float() for k, v in weights.items()})
model.eval()

with torch.no_grad():
    pred = model(torch.tensor(X)).numpy() * RUL_CAP

for unit in range(5):
    print(f"engine {unit + 1}: predicted {pred[unit]:5.1f} cycles left, "
          f"true {true_rul[unit]}")
print(f"RMSE on all 100 test engines: {rmse(np.minimum(true_rul, RUL_CAP), pred):.2f}")
