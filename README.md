# Turbofan Engine Remaining Useful Life (RUL) Prediction

Predicting how many flight cycles a jet engine has left before failure, using
NASA's C-MAPSS turbofan degradation dataset (subset FD001).

This is *predictive maintenance*: instead of replacing parts on a fixed
schedule, airlines use sensor data to service an engine just before it is
likely to fail. That saves money without giving up safety.

## The data

- 100 training engines, each run from healthy until failure
- 100 test engines, stopped at some point before failure. The true remaining
  life is given in `RUL_FD001.txt`
- For every cycle: 3 operating settings + 21 sensors (temperatures, pressures,
  fan and core speeds, ...)
- 7 sensors never change in FD001, so they are dropped, leaving 14

## Method

1. **Labels**: for a training engine, RUL = (last cycle) - (current cycle).
   The label is capped at 125 cycles, because early in life an engine shows no
   wear and its exact RUL can't be predicted.
2. **Scaling**: each sensor is scaled to [0, 1] using training data only.
3. **Windows**: the model looks at the last 30 cycles of sensor history.
4. **Models**
   - *Random Forest*: uses the last value, mean and trend (slope) of each
     sensor in the window
   - *1D CNN* (PyTorch): reads the raw 30 x 14 window directly
5. **Metrics**: RMSE in cycles, and the official C-MAPSS score, which punishes
   late predictions (predicting more life than is left) more than early ones,
   because a late prediction is the dangerous mistake.

## Results (FD001 test set)

| Model         | RMSE (cycles) | NASA score |
|---------------|---------------|------------|
| Random Forest | 11.9          | 223        |
| 1D CNN        | 14.8          | 400        |

Lower is better for both. The simple Random Forest with hand-made trend
features beats the small CNN here. Hand-made features are strong when the
dataset is small. Running `train.py` also saves `results/results.png`, which
shows sensor drift, CNN training loss, predicted vs. true RUL, and sensor
importance.

## Run it

```bash
pip install -r requirements.txt
python train.py
```

The data files are downloaded automatically into `data/` on the first run.
Training takes about a minute on a laptop CPU.

## Trained model

`cnn_model.pt` holds the trained 1D CNN weights (about 22 KB). To use it
without retraining:

```bash
python predict.py
```

This prints predictions for the first test engines and the RMSE on all 100
(14.76 cycles). Running `train.py` trains a new model and overwrites the file.

## Ideas for next steps

- Try an LSTM or a Transformer instead of the CNN
- Tune the window length and the RUL cap
- Extend to FD002-FD004 (several operating conditions and fault modes)
- Add prediction uncertainty (e.g. quantile regression or an ensemble)

## Reference

A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for
Aircraft Engine Run-to-Failure Simulation", PHM 2008. Data: NASA Prognostics
Center of Excellence data repository.
