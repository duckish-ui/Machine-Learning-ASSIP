# Short-Term Rainfall Forecasting: LSTM vs XGBoost vs Ensemble

A comparison of a deep-learning model (PyTorch **LSTM**) and a gradient-boosted tree model (**XGBoost**) for predicting rainfall at the next timestep. A **stacked ensemble** of the two beats both models on every metric.

Built during the Aspiring Scientists Summer Internship Program (ASSIP), 2025.

## Results

Test set: all observations from **2023–2024**, which the models never saw during training.

| Model | MAE (mm) ↓ | RMSE (mm) ↓ | R² ↑ |
|---|---|---|---|
| LSTM | 0.2085 | 1.5252 | 0.4139 |
| XGBoost | 0.2113 | 1.4785 | 0.4485 |
| **Stacked ensemble** | **0.1943** | **1.3762** | **0.5222** |

Compared with the stronger single model (XGBoost), the ensemble lowers RMSE by about **7%** and raises R² from 0.45 to **0.52**.

## Data

- **133,224** precipitation observations from the ASOS weather station at Houston Intercontinental Airport (IAH), **2012–2024**
- Target: `p01m`, rainfall in millimetres
- Split by time, not at random: train on 2012–2022, test on 2023–2024. This avoids leaking future data into training.

## How it works

**LSTM (PyTorch)**
- Sliding window of the previous 24–30 readings predicts the next one
- 2-layer LSTM with a linear output head, Adam optimizer, MinMax scaling
- Custom **peak-weighted loss**: a blend of standard MSE and an MSE that weights heavy-rain readings (> 1 mm) 5× more. Rain data is mostly zeros, so plain MSE learns to predict "no rain" and misses storms.

**XGBoost**
- Feature engineering: 24 lag features plus hour, day of week, month and year
- 1,000 trees, learning rate 0.01, max depth 5, row and column subsampling

**Stacked ensemble**
- A linear-regression meta-model learns how to combine the LSTM and XGBoost predictions into one forecast

## Repository

| File | What it is |
|---|---|
| `src/lstm_model.py` | LSTM data pipeline, training, evaluation and plots |
| `src/xgboost_model.py` | Feature engineering, XGBoost training and evaluation |
| `src/ensemble_model.py` | Loads both trained models, builds the ensemble and compares all three |
| `ASSIP_*.ipynb`, `Ensemble_LSTM_XGBoost_Model` | The original Colab notebooks, with outputs and plots |
| `combine.csv` | The IAH rainfall dataset |
| `lstm_rainfall_model.pth` | Trained LSTM weights |
| `xgb_rainfall_model.json` | Trained XGBoost model |

## Run it

```bash
pip install -r requirements.txt
```

The scripts in `src/` use `# %%` cells, so you can run them cell by cell in VS Code or Jupyter. They read data from `/content/` (the Colab default); change that path to where `combine.csv` lives.

To use Colab instead, upload a notebook and `combine.csv` (plus the two saved model files for the ensemble) and run all cells.

**Stack:** Python, PyTorch, XGBoost, scikit-learn, pandas, NumPy, Matplotlib

## License

MIT
