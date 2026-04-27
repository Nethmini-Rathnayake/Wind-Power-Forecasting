from flask import Flask, request, render_template_string, send_file, abort
from pathlib import Path
import io, json
import pandas as pd
import numpy as np
import onnxruntime as ort
import plotly.express as px
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

# Paths
BASE_DIR        = Path(r"L:\E21\SEM07\Data Analytics\Project 02\UI for Wind Model\Future_Trains")
MODEL_PATH      = BASE_DIR / "tcn_model.onnx"
X_SCALER_PATH   = BASE_DIR / "x_scaler.json"
Y_SCALER_PATH   = BASE_DIR / "y_scaler.json"

# REQUIRED GLOBAL DEFINITIONS 
FEATURE_CATEGORY = {
    "ANNUAL_AND_DAILY": [
        "temperature_2m",
        "relativehumidity_2m",
        "dewpoint_2m",
    ],
    "DAILY_AND_WEEKLY": [
        "windspeed_10m",
        "windspeed_100m",
        "winddirection_10m",
        "winddirection_100m",
        "windgusts_10m",
    ]
}

IMPUTATION_TEMPLATES = {}
TEMPLATE_PATHS = {
    # ANNUAL_AND_DAILY (Hour, Month)
    "temperature_2m":       BASE_DIR / "temperature_2m_template.json",
    "relativehumidity_2m":  BASE_DIR / "relativehumidity_2m_template.json",
    "dewpoint_2m":          BASE_DIR / "dewpoint_2m_template.json",
    # DAILY_AND_WEEKLY (Hour, DayOfWeek)
    "windspeed_10m":        BASE_DIR / "windspeed_10m_template.json",
    "windspeed_100m":       BASE_DIR / "windspeed_100m_template.json",
    "winddirection_10m":    BASE_DIR / "winddirection_10m_template.json",
    "winddirection_100m":   BASE_DIR / "winddirection_100m_template.json",
    "windgusts_10m":        BASE_DIR / "windgusts_10m_template.json",
}

try:
    for feature, path in TEMPLATE_PATHS.items():
        with open(path, "r", encoding="utf-8") as f:
            IMPUTATION_TEMPLATES[feature] = json.load(f)
    print("SUCCESS: All seasonal templates loaded.")
except Exception as e:
    raise SystemExit(f"FATAL: Failed to load one or more templates: {e}")

DATETIME = "Time"
TARGET = "Power"
LAGCOL = "POWERLAG"

# Inputs  (order MUST match training)
FEATURES = [
    "temperature_2m",
    "relativehumidity_2m",
    "dewpoint_2m",
    "windspeed_10m",
    "windspeed_100m",
    "winddirection_10m",
    "winddirection_100m",
    "windgusts_10m",
    "POWERLAG",  # 9th feature (index 8)
    "hour",
    "sin_day",
    "cos_day",
]

# The 9 fields shown in manual form
MANUAL_FEATURES = FEATURES[:9]

SEQ_LEN = 15

# Load model + scalers
def load_scaler_json(p: Path):
    d = json.load(open(p, "r", encoding="utf-8"))
    mean = np.array(d["mean"], dtype=np.float32)
    scale = np.array(d["scale"], dtype=np.float32)
    return mean, scale

try:
    sess = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    INAME = sess.get_inputs()[0].name
    ONAME = sess.get_outputs()[0].name
except Exception as e:
    raise SystemExit(f"FATAL: Failed to load ONNX model: {e}")

try:
    X_MEAN, X_SCALE = load_scaler_json(X_SCALER_PATH)
    Y_MEAN, Y_SCALE = load_scaler_json(Y_SCALER_PATH)
except Exception as e:
    raise SystemExit(f"FATAL: Failed to load scalers: {e}")

X_DIM = len(X_MEAN)
MODEL_D = sess.get_inputs()[0].shape[-1]
if MODEL_D != X_DIM:
    raise SystemExit(
        f"Model input size ({MODEL_D}) != X scaler size ({X_DIM}). "
        f"Artifacts mismatch; retrain/export with consistent FEATURES and order."
    )

def x_transform(X: np.ndarray) -> np.ndarray:
    X = X.astype(np.float32, copy=False)
    return (X - X_MEAN) / X_SCALE

def y_inverse(y_scaled: np.ndarray) -> np.ndarray:
    return (y_scaled * Y_SCALE + Y_MEAN)

# Data prep
def clean_and_prepare(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = df.columns.astype(str).str.strip()

    if DATETIME not in df.columns:
        raise ValueError(f"Missing datetime column '{DATETIME}'. Found: {list(df.columns)}")

    df[DATETIME] = pd.to_datetime(df[DATETIME], errors="coerce")
    df = df.dropna(subset=[DATETIME]).sort_values(DATETIME).set_index(DATETIME)

    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError(
            "FATAL: DataFrame index could not be converted to DatetimeIndex after cleaning. "
            "Check your 'Time' column data quality and format."
        )

    # Time & seasonal features
    df["hour"] = df.index.hour.astype(float)
    day_of_year = df.index.dayofyear.astype(float)
    df["sin_day"] = np.sin(2 * np.pi * day_of_year / 365.25)
    df["cos_day"] = np.cos(2 * np.pi * day_of_year / 365.25)

    base_features = [c for c in FEATURES if c not in ["POWERLAG", "hour", "sin_day", "cos_day"]]
    for col in base_features + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Template-based imputation
    df["month"] = df.index.month
    df["day_of_week"] = df.index.dayofweek

    for feature in base_features:
        if feature not in IMPUTATION_TEMPLATES:
            continue

        nan_mask = df[feature].isna()
        if not nan_mask.any():
            continue

        template_type = 'ANNUAL_AND_DAILY' if feature in FEATURE_CATEGORY["ANNUAL_AND_DAILY"] else 'DAILY_AND_WEEKLY'

        if template_type == 'ANNUAL_AND_DAILY':  # (hour, month)
            lookup_cols = ['hour', 'month']
        else:  # (hour, day_of_week)
            lookup_cols = ['hour', 'day_of_week']

        lookup_df = df.loc[nan_mask, lookup_cols]
        fallback_value = np.median(list(IMPUTATION_TEMPLATES[feature].values()))

        def get_impute_value(row):
            key = str(tuple(row.values.astype(int)))  # "(hour, month)" or "(hour, day_of_week)"
            return IMPUTATION_TEMPLATES[feature].get(key, fallback_value)

        imputed_values = lookup_df.apply(get_impute_value, axis=1)
        df.loc[nan_mask, feature] = imputed_values

    df = df.drop(columns=['month', 'day_of_week'])

    # Target and lag
    df = df.dropna(subset=[TARGET])
    df[LAGCOL] = df[TARGET].shift(1)
    df = df.dropna(subset=[LAGCOL])

    # Final safety check
    df = df.dropna(subset=FEATURES + [TARGET])
    return df

def make_sequences(df: pd.DataFrame):
    X = df[FEATURES].to_numpy(dtype=np.float32, copy=False)
    n = len(X)
    if n < SEQ_LEN + 1:
        return np.empty((0, SEQ_LEN, len(FEATURES)), dtype=np.float32), []

    seq = np.stack([X[i-SEQ_LEN:i] for i in range(SEQ_LEN, n)], axis=0).astype(np.float32, copy=False)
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
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        box-sizing: border-box;
        border: 4px solid rgba(255,255,255,.35);
        border-top-color: #fff;
        border-radius: 80%;
        animation: spin 1s linear infinite;
        transform: translate(-3px, -2px);
    }
    .rect-button {
        position: relative;
        padding: 10px 20px;
        border-radius: 12px; /* slight rounding, remove the circle */
        border: none;
        background: radial-gradient(circle at 30% 30%, #5cf4cd, #18a488);
        color: #fff;
        cursor: pointer;
        font-weight: 700;
        font-size: 0.95em;
        box-shadow: 
            0 10px 24px rgba(24,164,136,.35),
            inset 0 0 10px rgba(255,255,255,.35);
        transition: transform .08s ease, box-shadow .15s ease, filter .2s ease;
        user-select: none;
    }

/* Hover effect */
.rect-button:hover {
    transform: translateY(1px);
    filter: saturate(1.1);
}

/* Pressed effect */
.rect-button:active {
    transform: translateY(2px) scale(.98);
    box-shadow:
        0 6px 16px rgba(24,164,136,.25),
        inset 0 0 6px rgba(255,255,255,.4);
}
    @keyframes spin{from{transform:rotate(0)}to{transform:rotate(360deg)}}

    /* Match datetime input height to button height */
        input[type="datetime-local"] {
        height: 40px;           
        padding: 8px 10px;         /* Balanced padding */
        box-sizing: border-box;    /* Ensures height includes padding */
        border: 1px solid #ccd6dd;
        border-radius: 8px;
    }

    /* Manual form grid - 5 Columns (9 inputs → 5 + 4) */
    .grid-row {
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 10px;
    }

    .grid-row label {
        font-size:.85em;
        color:#333;
        display:block;
        white-space: nowrap;
    }

    .grid-row input {
        width:100%;
        max-width:90px;
        padding:8px 10px;
        border:1px solid #ccd6dd;
        border-radius:8px;
        outline:none;
    }

    .grid-row input:focus {
        border-color:#18a488;
        box-shadow:0 0 0 3px rgba(24,164,136,.15);
    }
    
    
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
        <div class="card" style="flex: 1 1 100%;">
            <div style="display:flex; align-items:center; justify-content:space-between;">
                <h3>Upload Data (CSV)</h3>
            </div>

            <form hx-post="/upload" hx-target="#results-area" hx-swap="innerHTML"
                  enctype="multipart/form-data"
                  style="display:flex; align-items:center; gap:14px; flex-wrap:wrap;">
                <input type="file" name="csv" accept=".csv" required>
                <button type="submit" class="circular-button">Predict<span class="htmx-indicator"></span></button>
            </form>

            <p class="muted" style="margin-top:10px">
                CSV must include <b>Time</b>, weather columns, and <b>Normalized Power</b>.
            </p>

            <div id="results-area"><div class="muted">Prediction charts and metrics will appear here after upload.</div></div>
        </div>

        <div class="card" style="flex: 1 1 100%;">
            <h3>Manual Feature Entry (One-step Forecast)</h3>
            <p class="muted">Enter the <b>current</b> features.</p>

            <form hx-post="/predict_one" hx-target="#manual-results" hx-swap="innerHTML">
                <div style="margin-bottom: 20px;">
                    <h4>Forecast Time Step (Required)</h4>
                    <div style="display: flex; gap: 10px; align-items: flex-end;">
                        <div>
                            <label for="forecast_time"> Time (Rounded)</label>
                            <input type="datetime-local" id="forecast_time" name="forecast_time"
                                   required style="width: 220px; border: 1px solid #ccd6dd;">
                        </div>
                        <button type="button" class="rect-button" onclick="set_to_current_time()">
                            Use Current Time
                        </button>
                    </div>
                    <p class="muted" style="margin-top: 8px; font-size: 0.8em;">
                        Input time is rounded: &lt;30 min to Floor hour. &ge;30 min to Ceiling hour.
                    </p>
                </div>

                <div class="grid-row">
                    {% for f in manual_features %}
                        <div>
                            <label for="{{ f }}">{{ f }}</label>
                            <input type="number" step="any" name="{{ f }}" id="{{ f }}" required>
                        </div>
                    {% endfor %}
                </div>

                <div style="margin-top:12px; display:flex; gap:12px; align-items:center;">
                    <button type="submit" class="circular-button" title="Predict">
                        Predict<span class="htmx-indicator"></span>
                    </button>
                    <span class="muted">Tip: <code>POWERLAG</code> is the last hour's actual Power.</span>
                </div>
            </form>

            <script>
                function set_to_current_time() {
                    const now = new Date();
                    if (now.getMinutes() >= 30) {
                        now.setHours(now.getHours() + 1);
                    }
                    now.setMinutes(0, 0, 0);
                    const offset = now.getTimezoneOffset() * 60000;
                    const localISOTime = (new Date(now - offset)).toISOString().slice(0, 16);
                    document.getElementById('forecast_time').value = localISOTime;
                }
                set_to_current_time();
            </script>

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
    return render_template_string(PAGE, features=FEATURES, manual_features=MANUAL_FEATURES)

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

    feat_mat = df[FEATURES].to_numpy(dtype=np.float32, copy=False)
    if feat_mat.shape[0] >= (SEQ_LEN - 1):
        _HIST_BUF = feat_mat[-(SEQ_LEN - 1):, :].copy()
    else:
        _HIST_BUF = None

    ts_df = pd.DataFrame({DATETIME: pd.to_datetime(stamps), "Actual Power": actual, "Predicted Power": yhat})
    fig_ts = px.line(ts_df, x=DATETIME, y=["Actual Power", "Predicted Power"], template="plotly_white",
                     title="Wind Power — Predicted vs Actual")
    fig_ts.update_traces(selector=dict(name="Predicted Power"), line=dict(width=3))
    fig_ts.update_layout(yaxis_title="Power (p.u)", xaxis_title="Time",
                         legend_title=None, margin=dict(l=10,r=10,t=50,b=10))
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
                          xaxis_title="Power (p.u)", yaxis_title="Predicted Power (p.u)",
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

    if _HIST_BUF is None or _HIST_BUF.shape != (SEQ_LEN - 1, X_DIM):
        return hx_error_box(f"History buffer not ready. Please upload a CSV first (needs at least {SEQ_LEN} valid rows).")

    time_str = request.form.get("forecast_time")
    if not time_str:
        return hx_error_box("Missing forecast time input.")

    try:
        input_dt = pd.to_datetime(time_str)

        if input_dt.minute >= 30:
            rounded_dt = input_dt.ceil(freq='H')
        else:
            rounded_dt = input_dt.floor(freq='H')

        hour_val = rounded_dt.hour
        day_of_year = rounded_dt.dayofyear
        sin_day_val = np.sin(2 * np.pi * day_of_year / 365.25)
        cos_day_val = np.cos(2 * np.pi * day_of_year / 365.25)
        time_features = [hour_val, sin_day_val, cos_day_val]
    except Exception as e:
        return hx_error_box(f"Invalid time format or rounding error: {e}")

    manual_features = MANUAL_FEATURES
    row_vals = []
    missing = []
    for f in manual_features:
        val = request.form.get(f, "").strip()
        if val == "":
            missing.append(f)
        else:
            row_vals.append(val)

    if missing:
        return hx_error_box(f"Missing fields: {missing}")

    try:
        physical_lag_values = [float(v) for v in row_vals]
    except Exception as e:
        return hx_error_box(f"Non-numeric input for physical features: {e}")

    final_row_values = physical_lag_values + time_features

    if len(final_row_values) != X_DIM:
        return hx_error_box(f"Internal error: Final input row has {len(final_row_values)} features, expected {X_DIM}.")

    try:
        row = np.array(final_row_values, dtype=np.float32).reshape(1, X_DIM)
    except Exception as e:
        return hx_error_box(f"Numpy array creation failed: {e}")

    Xblock = np.vstack([_HIST_BUF, row])
    try:
        y_pred = run_onnx_on_sequences(Xblock[np.newaxis, ...])[0]
    except Exception as e:
        return hx_error_box(f"Inference failed: {e}")

    _HIST_BUF = Xblock[1:, :]

    return (f"<div class='metric-box'>"
            f"<div class='metric-value'>{y_pred:.6f}</div>"
            f"<div class='metric-label'>Predicted Power (pu)</div>"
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
    return send_file(b, mimetype="text/csv", as_attachment=True,
                     download_name="tcn_predictions.csv")

if __name__ == "__main__":
    app.run(debug=True)
