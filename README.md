# Wind Power Forecasting System

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Framework](https://img.shields.io/badge/Framework-Flask-lightgrey)
![Model](https://img.shields.io/badge/Model-TCN%20%7C%20ONNX-green)

An end-to-end short-term wind power forecasting pipeline using a **Temporal Convolutional Network (TCN)** to predict wind energy generation from meteorological data. Includes model training, validation, and a **Flask web interface** with interactive Plotly visualisations.

---

## Table of Contents

- [Project Structure](#project-structure)
- [Model Architecture — TCN](#model-architecture--tcn)
- [Flask Web Interface](#flask-web-interface)
- [Getting Started](#getting-started)
- [Tech Stack](#tech-stack)
- [TCN Receptive Field Visualisation](#tcn-receptive-field-visualisation)
- [License](#license)

---

## Project Structure

```
Wind-Power-Forecasting/
├── notebooks/
│   ├── tcn/
│   │   ├── TCN_Model.ipynb
│   │   ├── TCN_Model_NewData.ipynb
│   │   ├── TCN_Validation.ipynb
│   │   ├── TCN_Validation_Ongoing.ipynb
│   │   └── TCN_Validation_NewData.ipynb
│   ├── baselines/
│   │   ├── SARIMAX_Model.ipynb
│   │   ├── SARIMAX_NewData.ipynb
│   │   └── Combined_Model.ipynb
│   ├── hybrid/
│   │   └── SARIMAX_TCN_RF.ipynb
│   └── Nikm.ipynb
├── app/
│   ├── app.py
│   ├── update.py
│   ├── update_ongoing.py
│   ├── update_ongoing1.py
│   ├── update_interpolation.py
│   ├── app_01.py / app_02.py
│   ├── models/
│   │   ├── tcn_model.onnx
│   │   ├── x_scaler.json
│   │   └── y_scaler.json
│   ├── future_trains/
│   │   ├── tcn_model.onnx
│   │   ├── x_scaler.json / y_scaler.json
│   │   └── *_template.json
│   └── static/
│       └── turbine.gif
├── scripts/
│   └── plot_receptive_field.py
├── data/
│   ├── WindPowerForecastingData.xlsx
│   └── correlation_seasonal_diff_s24.csv
├── outputs/
│   ├── output.png / output_Full.png / output_test*.png / output_vali*.png
│   └── correlation_matrix.csv
├── requirements.txt
└── requirements-dev.txt
```

| File / Folder | Description |
|---------------|-------------|
| `notebooks/tcn/` | TCN model training and validation notebooks |
| `notebooks/baselines/` | SARIMAX and combined baseline model notebooks |
| `notebooks/hybrid/` | Hybrid SARIMAX + TCN + Random Forest notebook |
| `notebooks/Nikm.ipynb` | Exploratory / experimental notebook |
| `app/app.py` | Main Flask web application |
| `app/update.py` | Forecast update script (standard) |
| `app/update_ongoing.py` | Forecast update script (ongoing / live data) |
| `app/update_ongoing1.py` | Forecast update script variant |
| `app/update_interpolation.py` | Forecast update script with interpolation |
| `app/models/` | Exported ONNX model and scalers for inference |
| `app/future_trains/` | Updated model artefacts (ONNX + per-feature scaler templates) |
| `app/static/` | Static web assets (turbine animation) |
| `scripts/plot_receptive_field.py` | TCN receptive field visualisation script |
| `data/` | Raw input data and feature correlation analysis |
| `outputs/` | Model prediction plots and correlation matrices |
| `requirements.txt` | Core dependencies for running the web UI |
| `requirements-dev.txt` | Full development environment (Jupyter, ONNX export tools) |

---

## Model Architecture — TCN

A **Temporal Convolutional Network (TCN)** was selected for its ability to capture long-range temporal dependencies in meteorological time-series data — outperforming RNNs/LSTMs on sequence tasks with lower computational overhead.

**Key design:**
- Exponentially growing dilations (`1, 2, 4, ...`) to expand receptive field without depth penalty
- Kernel size: `3`, Layers: `3`, Dilation base: `2`
- Sequence length: `24` timesteps (hourly data → 24-hour lookback window)
- Exported to **ONNX** format for fast CPU inference in production

**Input features:**
- `temperature_2m`, `relativehumidity_2m`, `dewpoint_2m`
- `windspeed_10m`, `windspeed_100m`, `winddirection_10m`, `winddirection_100m`
- `windgusts_10m`

**Target:** Wind Power output (kW)

**Results:**
- R² ≈ **0.98**

---

## Flask Web Interface

An interactive web dashboard for uploading CSV data and generating forecasts with performance metrics.

**Features:**
- Upload historical wind data (CSV)
- Runs TCN inference via ONNX Runtime (CPU)
- Displays interactive **Plotly** charts (actual vs predicted)
- Shows metrics: **MAE**, **RMSE**, **R²**
- Download forecast results

**Run locally:**
```bash
cd app
python app.py
```
Then open: [http://127.0.0.1:5000](http://127.0.0.1:5000)

---

## Getting Started

### Prerequisites

- Python 3.10+
- pip
- Jupyter Notebook or JupyterLab (for model training notebooks)

### Installation

```bash
pip install -r requirements.txt
```

### Usage

**For TCN model training:**
```bash
jupyter notebook notebooks/tcn/TCN_Model.ipynb
```

**For the web UI:**
```bash
python app/app.py
```

---

## Tech Stack

| Component | Tools |
|-----------|-------|
| Model | TensorFlow / Keras, TCN |
| Baseline | SARIMAX, Random Forest |
| Inference | ONNX Runtime |
| Web Interface | Flask, Plotly |
| Data Processing | Pandas, NumPy, Scikit-learn |
| Visualisation | Matplotlib, Plotly |

---

## TCN Receptive Field Visualisation

Run `scripts/plot_receptive_field.py` to visualise how the TCN receptive field grows with depth:

```bash
python scripts/plot_receptive_field.py
```

Configure the parameters at the bottom of the file:
```python
YOUR_KERNEL_SIZE = 3
YOUR_NUMBER_OF_LAYERS = 3
DILATION_BASE = 2
```

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
