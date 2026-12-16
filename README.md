# Turbofan Remaining Useful Life

A coursework benchmark using NASA C-MAPSS **simulated** turbofan data. The default model estimates remaining operation cycles from a fixed window of sensor readings. This is a benchmark, not an aviation maintenance tool.

## What to review

- [Dataset notes](dataset/readme.txt): FD001 has 100 run-to-failure training trajectories and 100 truncated test trajectories; it covers one operating condition and one fault mode.
- [Preprocessing](src/preprocess.py): constructs RUL targets, caps them at 125 cycles, and applies a training-file min-max scaler.
- [Training](src/train.py): the default model is CNN + bidirectional LSTM + attention. Training and validation windows are grouped by engine ID. The scaler is fit on the entire training file before this split, so the validation features are not fully isolated from preprocessing. The official FD001 test file is not used to fit that scaler.
- [Evaluation](src/evaluate.py): one final window per test engine, with RMSE, MAE and the asymmetric NASA-style score. A separate Transformer training option exists; the default evaluator loads the CNN/BiLSTM checkpoint.
- [Saved plot](outputs/plots/pred_vs_actual.png) and [course report](report/final_report.md): existing course artifacts, not results of a fresh retraining.

## Reproduce the default benchmark

From the repository root with Python 3.10+:

```sh
python -m venv .venv
# Activate .venv for your shell.
python -m pip install -r requirements.txt
python -m src.train
python -m src.evaluate
```

Training creates the scaler and model checkpoint; evaluation expects that checkpoint. The repository does not pin every library or bundle the model checkpoint, so report the runtime and actual metrics of your own run rather than assuming exact reproduction.

Earlier documentation quoted conflicting results: the former README listed 15.62 RMSE / 11.43 MAE, while the course report lists 15.11 RMSE / 12.07 MAE. Neither pair is tied here to a freshly reproduced run. Use a new evaluation with retained configuration and metrics before citing model performance. The baseline below is independently reproducible from the committed files.

### Reference baseline (standard library only)

Predict the mean observed training lifetime minus the test engine's last observed cycle. Clamp the prediction to 0–125 cycles; cap the test labels at 125 to match the evaluator. This uses no sensors and never fits to test labels.

```python
from math import sqrt
from pathlib import Path
from statistics import mean

def final_cycles(file):
    result = {}
    for line in Path("dataset", file).read_text().splitlines():
        engine, cycle, *_ = line.split()
        key, value = int(engine), int(cycle)
        result[key] = max(value, result.get(key, 0))
    return result

lifetime = mean(final_cycles("train_FD001.txt").values())
test = final_cycles("test_FD001.txt")
actual = [min(125, int(line)) for line in Path("dataset/RUL_FD001.txt").read_text().split()]
errors = [min(125, max(0, lifetime - test[i])) - y for i, y in enumerate(actual, 1)]
print(f"n={len(errors)} MAE={mean(map(abs, errors)):.2f} RMSE={sqrt(mean(e*e for e in errors)):.2f}")
```

Run from the repository root. Expected: `n=100 MAE=26.94 RMSE=36.08` (cycles).

## Try the interfaces locally

After training, run `python -m uvicorn api.main:app --port 8000` for [FastAPI](api/main.py) or `python -m streamlit run app/streamlit_app.py` for [Streamlit](app/streamlit_app.py). The API exposes `/health`, `/model/info` (input feature order) and `/docs`, along with the prediction endpoint.

Multiple dropout passes provide an exploratory indication of model variation. The displayed mean ± two standard deviations is **not a validated 95% coverage guarantee**. Results for FD001 do not establish performance across other operating conditions, faults or real aircraft.

## Contributors

Abhinav Kumar, Aditya Singh and Suryansh Chauhan.
