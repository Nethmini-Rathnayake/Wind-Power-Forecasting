from flask import Flask, request, render_template_string, send_file, abort
from pathlib import Path
import io, json
import pandas as pd
import numpy as np
import onnxruntime as ort
import plotly.express as px
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

# Paths
BASE_DIR      = Path(r"L:\E21\SEM07\Data Analytics\Project 02\UI for Wind Model")
MODEL_PATH    = BASE_DIR / "tcn_model.onnx"
X_SCALER_PATH = BASE_DIR / "x_scaler.json"
Y_SCALER_PATH = BASE_DIR / "y_scaler.json"

DATETIME = "Time"
TARGET   = "Power"
LAGCOL   = "POWERLAG"

# Inputs 
FEATURES = [
    "temperature_2m",
    "relativehumidity_2m",
    "dewpoint_2m",
    "windspeed_10m",
    "windspeed_100m",
    "winddirection_10m",
    "winddirection_100m",
    "windgusts_10m",
    "POWERLAG",
]

SEQ_LEN = 24  # hours of history the TCN sees

# Load model + scalers

def load_scaler_json(p: Path):
    d = json.load(open(p, "r", encoding="utf-8"))
    mean  = np.array(d["mean"],  dtype=np.float32)
    scale = np.array(d["scale"], dtype=np.float32)
    return mean, scale

try:
    sess  = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    INAME = sess.get_inputs()[0].name
    ONAME = sess.get_outputs()[0].name
except Exception as e:
    raise SystemExit(f"FATAL: Failed to load ONNX model: {e}")

try:
    X_MEAN, X_SCALE = load_scaler_json(X_SCALER_PATH)
    Y_MEAN, Y_SCALE = load_scaler_json(Y_SCALER_PATH)
except Exception as e:
    raise SystemExit(f"FATAL: Failed to load scalers: {e}")

X_DIM   = len(X_MEAN)
MODEL_D = sess.get_inputs()[0].shape[-1]
if MODEL_D != X_DIM:
    raise SystemExit(f"Model input size ({MODEL_D}) != X scaler size ({X_DIM}). "
                     f"Artifacts mismatch; retrain/export with consistent FEATURES and order.")

def x_transform(X: np.ndarray) -> np.ndarray:
    X = X.astype(np.float32, copy=False)
    return (X - X_MEAN) / X_SCALE

def y_inverse(y_scaled: np.ndarray) -> np.ndarray:
    return y_scaled * Y_MEAN.__class__(1) * 0 + (y_scaled * Y_SCALE + Y_MEAN)  # keep shape
   
# Data prep

def clean_and_prepare(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = df.columns.astype(str).str.strip()

    # Basic time cleaning
    if DATETIME not in df.columns:
        raise ValueError(f"Missing datetime column '{DATETIME}'. Found: {list(df.columns)}")

    df[DATETIME] = pd.to_datetime(df[DATETIME], errors="coerce")
    df = df.dropna(subset=[DATETIME]).sort_values(DATETIME).set_index(DATETIME)

    # Required base features (excluding lag – we will create that)
    base_features = [c for c in FEATURES if c != LAGCOL]

    missing_inputs = [c for c in base_features if c not in df.columns]
    if TARGET not in df.columns:
        missing_inputs.append(TARGET)

    if missing_inputs:
        raise ValueError(f"Missing required columns (before lag creation): {missing_inputs}. "
                         f"Found: {list(df.columns)}")

    # Coerce to numeric (features + target)
    for col in base_features + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Interpolate ONLY feature columns over time (NOT the target)
    #    This fills gaps in weather / input variables.
    df[base_features] = df[base_features].interpolate(
        method="time",
        limit_direction="both"
    )

    # Drop rows where target Power is missing
    df = df.dropna(subset=[TARGET])

    # Create / clean POWERLAG from cleaned target
    #    Even if POWERLAG exists in CSV, recompute to keep it consistent.
    df[LAGCOL] = df[TARGET].shift(1)

    # Drop the first row (lag is NaN there) and any weird leftovers
    df = df.dropna(subset=[LAGCOL])

    # Final safety check – no NaNs in features + target
    df = df.dropna(subset=FEATURES + [TARGET])

    return df


def make_sequences(df: pd.DataFrame):
    X = df[FEATURES].to_numpy(dtype=np.float32, copy=False)
    n = len(X)
    if n < SEQ_LEN + 1:
        return np.empty((0, SEQ_LEN, len(FEATURES)), dtype=np.float32), []

    seq    = np.stack([X[i-SEQ_LEN:i] for i in range(SEQ_LEN, n)], axis=0).astype(np.float32, copy=False)
    stamps = list(df.index[SEQ_LEN:])
    return seq, stamps

def run_onnx_on_sequences(X_seq: np.ndarray) -> np.ndarray:
    Xs = x_transform(X_seq).astype(np.float32, copy=False)
    y_scaled = sess.run([ONAME], {INAME: Xs})[0].reshape(-1)
    y_pred   = y_inverse(y_scaled).reshape(-1)
    return y_pred

def calculate_metrics(actual: np.ndarray, yhat: np.ndarray):
    mae  = mean_absolute_error(actual, yhat)
    rmse = np.sqrt(mean_squared_error(actual, yhat))  
    r2   = r2_score(actual, yhat)
    return mae, rmse, r2

# CSS
CSS = """
<style>
  body{font-family:system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Ubuntu,'Helvetica Neue',sans-serif;margin:24px;background:#f4f7f9}
  .container{display:flex; gap:20px; flex-wrap:wrap;}
  .card{border:1px solid #e0e0e0; border-radius:12px; padding:20px; margin-bottom:16px; background:#fff; flex: 1 1 520px; box-shadow: 0 4px 12px rgba(0,0,0,.08);}
  .muted{color:#666; font-style:italic;}

  .metric-grid{display:flex; gap:10px; margin:10px 0 0; text-align:center;}
  .metric-box{padding:10px; border-radius:10px; background:#f0f7ff; border:1px solid #cce5ff; flex-grow:1;}
  .metric-value{font-size:1.5em; font-weight:700; color:#0056b3;}
  .metric-label{font-size:0.85em; color:#555;}

  button{padding:10px 18px; border-radius:8px; border:none; background:#007bff; color:#fff; cursor:pointer; font-weight:600; transition:background .2s}
  button:hover{background:#0056b3;}

  /* Round dynamic buttons */
  .circular-button {
    position: relative; height:64px; width:64px; padding: 0; border-radius:50%; border:none;
    background: radial-gradient(circle at 30% 30%, #5cf4cd, #18a488);
    color:#fff; cursor:pointer; font-weight:800; font-size:1.05em;
    display:inline-flex; align-items:center; justify-content:center;
    box-shadow:0 10px 24px rgba(24,164,136,.35), inset 0 0 10px rgba(255,255,255,.35);
    transition: transform .08s ease, box-shadow .15s ease, filter .2s ease;
    user-select:none;
  }
  .circular-button:hover{ transform: translateY(1px); filter: saturate(1.1); }
  .circular-button:active{ transform: translateY(2px) scale(.98); box-shadow:0 6px 16px rgba(24,164,136,.25), inset 0 0 6px rgba(255,255,255,.4); }

  .htmx-indicator{display:none;}
  .htmx-request .circular-button .htmx-indicator{
    display: block;
    position: absolute;
    top: 0;        /* if it's off, nudge by -1px or +1px */
    left: 0;       /* same here */
    width: 100%;
    height: 100%;
    box-sizing: border-box;  /* CRUCIAL for ring alignment */
    border: 4px solid rgba(255,255,255,.35);  /* tweak thickness here */
    border-top-color: #fff;
    border-radius: 80%;
    animation: spin 1s linear infinite;
    transform: translate(-3px, -2px);
  }
  @keyframes spin{from{transform:rotate(0)}to{transform:rotate(360deg)}}

  /* Manual form grid */
  .grid-row {
    display: grid;
    /* Forces 5 columns, each taking an equal fraction of space */
    grid-template-columns: repeat(5, 1fr);
    gap: 10px;
}

.grid-row-4 {
    display: grid;
    /* Forces 4 columns */
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
}
  .grid label{font-size:.85em; color:#333}
  .grid input{width:100%; padding:8px 10px; border:1px solid #ccd6dd; border-radius:8px; outline:none}
  .grid input:focus{border-color:#18a488; box-shadow:0 0 0 3px rgba(24,164,136,.15)}
</style>
"""

PAGE = """<!doctype html><html><head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<script src="https://unpkg.com/htmx.org@1.9.12"></script>
<title>Wind Power TCN Dashboard</title>
""" + CSS + """
<script>
  function updateTime(){
    const now = new Date();
    const opts = {year:'numeric', month:'short', day:'numeric', hour:'2-digit', minute:'2-digit', second:'2-digit'};
    document.getElementById('current-time').textContent = now.toLocaleTimeString('en-US', opts);
  }
  document.addEventListener('DOMContentLoaded', ()=>{ updateTime(); setInterval(updateTime, 1000); });
</script>
</head><body>

  <div id="current-time-container" style="position:absolute; top:10px; right:10px; padding:6px 10px; background:#e9ecef; border-radius:6px;">
    Time: <span id="current-time"></span>
  </div>

  <h2 style="display:flex; align-items:center; gap:12px;">
    <img src="/static/turbine.gif" alt="Turbine" style="height:72px; border-radius: 10px;">
    Wind Power TCN Prediction Dashboard
  </h2>

  <div class="container">
    <!-- CSV Prediction Card -->
    <div class="card" style="flex: 1 1 100%;">
      <div style="display:flex; align-items:center; justify-content:space-between;">
        <h3>Upload Data (CSV)</h3>
      </div>

      <form hx-post="/upload" hx-target="#results-area" hx-swap="innerHTML" enctype="multipart/form-data" style="display:flex; align-items:center; gap:14px; flex-wrap:wrap;">
        <input type="file" name="csv" accept=".csv" required>
        <button type="submit" class="circular-button">Predict<span class="htmx-indicator"></span></button>
      </form>

      <p class="muted" style="margin-top:10px">
        CSV must include <b>Time</b>, weather columns, and <b>Power</b>.
        Window length = <b>""" + str(SEQ_LEN) + """</b>.
      </p>

      <div id="results-area"><div class="muted">Prediction charts and metrics will appear here after upload.</div></div>
    </div>

    <!-- Manual Feature Entry Card -->
    <div class="card" style="flex: 1 1 100%;">
      <h3>Manual Feature Entry (One-step Forecast)</h3>
      <p class="muted">Uses the last """ + str(SEQ_LEN-1) + """ rows from your last CSV upload as history.<br>
      Enter the <b>current</b> features.</p>

      <form hx-post="/predict_one" hx-target="#manual-results" hx-swap="innerHTML">
        <div class="grid-row">
            {% for f in features[:5] %}
                <div>
                    <label for="{{ f }}">{{ f }}</label>
                    <input type="number" step="any" name="{{ f }}" id="{{ f }}" required>
                </div>
            {% endfor %}
        </div>

        <div class="grid-row" style="grid-template-columns: repeat(4, 1fr); margin-top: 10px;">
            {% for f in features[5:] %}
                <div>
                    <label for="{{ f }}">{{ f }}</label>
                    <input type="number" step="any" name="{{ f }}" id="{{ f }}" required>
                </div>
            {% endfor %}
        </div>
        
        <div style="margin-top:12px; display:flex; gap:12px; align-items:center;">
          <button type="submit" class="circular-button" title="Predict">Predict<span class="htmx-indicator"></span></button>
          <span class="muted">Tip: <code>POWERLAG</code> is the last hour's actual Power.</span>
        </div>
      </form>

      <div id="manual-results" style="margin-top:12px;">
        <div class="muted">No manual prediction yet.</div>
      </div>
    </div>
  </div>

</body></html>
"""

RESULTS_TEMPLATE = """{% if stamps %}
  <div style="margin: 10px 0 20px;">
    <h4 style="margin:0 0 8px">Predicted vs Actual (Time Series)</h4>
    {{ chart_ts|safe }}
  </div>

  <div style="margin-bottom: 20px;">
    <h4 style="margin:0 0 8px">Parity Plot (Predicted vs Actual)</h4>
    {{ chart_parity|safe }}
  </div>

  <h4 style="margin-top: 10px; margin-bottom: 12px;">Error Metrics</h4>
  <div class="metric-grid">
    <div class="metric-box"><div class="metric-value">{{ '%.4f'|format(mae) }}</div><div class="metric-label">MAE</div></div>
    <div class="metric-box"><div class="metric-value">{{ '%.4f'|format(rmse) }}</div><div class="metric-label">RMSE</div></div>
    <div class="metric-box"><div class="metric-value">{{ '%.4f'|format(r2) }}</div><div class="metric-label">R²</div></div>
  </div>

  <form action="/download" method="get" style="margin-top: 16px;">
    <button type="submit">Download predictions CSV</button>
  </form>
{% else %}
  <div class="muted">Data has too few rows (need at least {{ seq_len + 1 }}) to form sequences.</div>
{% endif %}
"""

# Flask 
app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB

def hx_error_box(msg: str):
    return render_template_string(
        "<div style='padding:12px;border:1px solid #f00;color:#900;background:#fee;border-radius:8px;'>"
        "<strong>Error:</strong> {{m}}</div>", m=msg
    )

_LAST_PRED = {"stamps": None, "y": None, "actual": None}
_HIST_BUF  = None   # (SEQ_LEN-1, X_DIM) latest window from last CSV upload

@app.get("/")
def index():
    return render_template_string(PAGE, features=FEATURES)

@app.post("/upload")
def upload():
    global _LAST_PRED, _HIST_BUF

    f = request.files.get("csv")
    if not f or f.filename == "":
        return hx_error_box("No CSV file uploaded.")

    try:
        raw = pd.read_csv(f)
    except Exception as e:
        return hx_error_box(f"Failed to read CSV: {e}")

    try:
        df = clean_and_prepare(raw)
    except Exception as e:
        return hx_error_box(str(e))

    if len(FEATURES) != X_DIM:
        return hx_error_box(f"FEATURES has {len(FEATURES)} items but X scaler expects {X_DIM}. Artifacts mismatch.")
    if MODEL_D != X_DIM:
        return hx_error_box(f"Model input size ({MODEL_D}) != scaler size ({X_DIM}). Export ONNX/Scalers together.")

    Xseq, stamps = make_sequences(df)
    if len(Xseq) == 0:
        return render_template_string(RESULTS_TEMPLATE, stamps=[], seq_len=SEQ_LEN)

    try:
        yhat = run_onnx_on_sequences(Xseq)
    except Exception as e:
        return hx_error_box(f"ONNX inference failed: {e}")

    actual = df[TARGET].iloc[SEQ_LEN:].to_numpy(dtype=float, copy=False)
    mae, rmse, r2 = calculate_metrics(actual, yhat)

    # Prepare history buffer for manual prediction: last SEQ_LEN-1 rows
    feat_mat = df[FEATURES].to_numpy(dtype=np.float32, copy=False)
    if feat_mat.shape[0] >= (SEQ_LEN - 1):
        _HIST_BUF = feat_mat[-(SEQ_LEN - 1):, :].copy()
    else:
        _HIST_BUF = None  # not enough history data

    # Charts
    ts_df = pd.DataFrame({DATETIME: pd.to_datetime(stamps), "Actual Power": actual, "Predicted Power": yhat})
    fig_ts = px.line(ts_df, x=DATETIME, y=["Actual Power", "Predicted Power"], template="plotly_white",
                     title="Wind Power — Predicted vs Actual")
    fig_ts.update_traces(selector=dict(name="Predicted Power"), line=dict(width=3))
    fig_ts.update_layout(yaxis_title="Power (MW)", xaxis_title="Time", legend_title=None, margin=dict(l=10,r=10,t=50,b=10))
    chart_ts = fig_ts.to_html(full_html=False, include_plotlyjs='cdn')

    par_df = pd.DataFrame({"Actual Power": actual, "Predicted Power": yhat})
    lo = float(np.min([par_df["Actual Power"].min(), par_df["Predicted Power"].min()]))
    hi = float(np.max([par_df["Actual Power"].max(), par_df["Predicted Power"].max()]))
    pad = 0.02 * (hi - lo) if hi > lo else 1.0
    lo, hi = lo - pad, hi + pad

    fig_par = px.scatter(par_df, x="Actual Power", y="Predicted Power", template="plotly_white",
                         title="Parity (Predicted vs Actual)")
    fig_par.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(dash="dash"))
    fig_par.update_layout(xaxis_range=[lo, hi], yaxis_range=[lo, hi],
                          xaxis_title="Actual Power (MW)", yaxis_title="Predicted Power (MW)",
                          margin=dict(l=10,r=10,t=50,b=10))
    chart_parity = fig_par.to_html(full_html=False, include_plotlyjs='cdn')

    _LAST_PRED["stamps"] = stamps
    _LAST_PRED["y"]      = yhat
    _LAST_PRED["actual"] = actual

    return render_template_string(
        RESULTS_TEMPLATE,
        stamps=stamps, seq_len=SEQ_LEN,
        chart_ts=chart_ts, chart_parity=chart_parity,
        mae=mae, rmse=rmse, r2=r2
    )

@app.post("/predict_one")
def predict_one():
    global _HIST_BUF

    # Need history from last CSV
    if _HIST_BUF is None or _HIST_BUF.shape != (SEQ_LEN - 1, X_DIM):
        return hx_error_box(f"History buffer not ready. Please upload a CSV first (needs at least {SEQ_LEN} valid rows).")

    # Collect manual fields in FEATURE order
    row_vals = []
    missing = []
    for f in FEATURES:
        val = request.form.get(f, "").strip()
        if val == "":
            missing.append(f)
        else:
            row_vals.append(val)

    if missing:
        return hx_error_box(f"Missing fields: {missing}")

    try:
        row = np.array([float(v) for v in row_vals], dtype=np.float32).reshape(1, X_DIM)
    except Exception as e:
        return hx_error_box(f"Non-numeric input: {e}")

    Xblock = np.vstack([_HIST_BUF, row])  # (SEQ_LEN, X_DIM)
    try:
        y_pred = run_onnx_on_sequences(Xblock[np.newaxis, ...])[0]
    except Exception as e:
        return hx_error_box(f"Inference failed: {e}")

    # Slide the history window forward
    _HIST_BUF = Xblock[1:, :]

    return (f"<div class='metric-box'>"
            f"<div class='metric-value'>{y_pred:.6f}</div>"
            f"<div class='metric-label'>Predicted Power (MW)</div>"
            f"</div>"
            f"<div class='muted' style='margin-top:8px;'>History window advanced. You can submit the next timestep.</div>")

@app.get("/download")
def download():
    stamps = _LAST_PRED["stamps"]
    y      = _LAST_PRED["y"]
    actual = _LAST_PRED["actual"]
    if stamps is None or y is None:
        abort(400, "No predictions yet in this session.")
    out = pd.DataFrame({"timestamp": stamps, "y_pred": y, "y_actual": actual})
    b = io.BytesIO(out.to_csv(index=False).encode("utf-8"))
    return send_file(b, mimetype="text/csv", as_attachment=True, download_name="tcn_predictions.csv")

if __name__ == "__main__":
    app.run(debug=True)
