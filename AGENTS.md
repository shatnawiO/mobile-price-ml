# Guide for AI agents

## Goal
Classify phones into price_range 0-3. Keep the pipeline reproducible and the code modular.

## Where to change things
- Paths, seed, split size, CV folds: `src/mobile_price/config.py`
- Add or remove a model: `src/mobile_price/models.py` (`get_models` and `get_param_grids`, keys must match)
- Training logic and saved artifacts: `src/mobile_price/train.py`
- Plots: `src/mobile_price/reporting.py`
- Inference API: `src/mobile_price/predict.py`
- CLI: `main.py`

## Commands
- Train: `python main.py train`
- Predict on test.csv: `python main.py predict`
- Tests: `pytest -q tests`

## Conventions
- Never read or write file paths directly; use the properties on `Config`.
- The saved model is a dict with keys `model`, `features`, `label_names`. Keep that format; `predict.py` depends on it.
- Tune and select models using the validation split only. `test.csv` has no labels.
- Keep `random_state` tied to `cfg.seed`.
- After any change, run the tests and `python main.py train`, then check `artifacts/metrics.json`.

## Known facts
- Data has 2000 train rows, 20 features, 4 balanced classes, no missing values.
- `ram` is by far the most informative feature.
- Current best: Logistic Regression, validation accuracy about 0.975.

## Ideas for improvement
- Add feature engineering (e.g. screen area from px_height * px_width, sc_h * sc_w).
- Try calibrated probabilities for SVM, or a small neural network.
- Add a stratified k-fold evaluation of the final tuned models.
