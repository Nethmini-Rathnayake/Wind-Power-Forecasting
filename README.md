# 🌬️ Wind Power Forecasting System

An end-to-end short-term wind power forecasting pipeline using a **Temporal Convolutional Network (TCN)** to predict wind energy generation from meteorological data. Includes model training, validation, and a **Flask web interface** with interactive Plotly visualisations.

---

## 📁 Project Structure

| File / Folder | Description |
|---------------|-------------|
| `TCN Model.ipynb` | Core TCN model training notebook |
| `New_Data_TCN_Model.ipynb` | TCN training on updated dataset |
| `Validation__TCN.ipynb` | Validation of TCN predictions |
| `Validation__TCN_ongoing.ipynb` | Ongoing validation with live data |
| `Validation_Check_New_Data_TCN.ipynb` | Validation checks on new data |
| `Proposed_Sarimax+TCN+RF.ipynb` | Hybrid SARIMAX + TCN + Random Forest model |
| `Sarimax Model.ipynb` | Standalone SARIMAX baseline model |
| `New_data_Sarimax.ipynb` | SARIMAX on updated dataset |
| `Combined Model.ipynb` | Combined model experiments |
| `Architecture_Summary.py` | TCN receptive field visualisation script |
| `artifacts_runtime/` | Exported ONNX model + scalers for inference |
| `UI for Wind Model/` | Flask web app for interactive forecasting |

---

## 🧠 Model Architecture — TCN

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
- ✅ R² ≈ **0.98**

---

## 🖥️ Flask Web Interface

An interactive web dashboard for uploading CSV data and generating forecasts with performance metrics.

**Features:**
- Upload historical wind data (CSV)
- Runs TCN inference via ONNX Runtime (CPU)
- Displays interactive **Plotly** charts (actual vs predicted)
- Shows metrics: **MAE**, **RMSE**, **R²**
- Download forecast results

**Run locally:**
```bash
cd "UI for Wind Model"
python UI_Wind_Power_Pred.py
```
Then open: [http://127.0.0.1:5000](http://127.0.0.1:5000)

---

## 🚀 Getting Started

```bash
pip install -r requirements.txt
```

**For TCN model training:**
```bash
jupyter notebook "TCN Model.ipynb"
```

**For the web UI:**
```bash
python "UI for Wind Model/UI_Wind_Power_Pred.py"
```

---

## 🛠️ Tech Stack

| Component | Tools |
|-----------|-------|
| Model | TensorFlow / Keras, TCN |
| Baseline | SARIMAX, Random Forest |
| Inference | ONNX Runtime |
| Web Interface | Flask, Plotly |
| Data Processing | Pandas, NumPy, Scikit-learn |
| Visualisation | Matplotlib, Plotly |

---

## ⚙️ TCN Receptive Field Visualisation

Run `Architecture_Summary.py` to visualise how the TCN receptive field grows with depth:

```bash
python Architecture_Summary.py
```

Configure the parameters at the bottom of the file:
```python
YOUR_KERNEL_SIZE = 3
YOUR_NUMBER_OF_LAYERS = 3
DILATION_BASE = 2
```
