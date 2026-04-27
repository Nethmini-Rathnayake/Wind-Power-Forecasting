from flask import Flask, request, render_template_string, send_file, abort
from pathlib import Path
import io, json
import pandas as pd
import numpy as np
import onnxruntime as ort
import plotly.express as px
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

# http://127.0.0.1:5000/ path to run locally
# python "L:\E21\SEM07\Data Analytics\Project 02\UI for Wind Model\UI_Wind_Power_Pred.py" 

# configuration
MODEL   = Path(r"L:\E21\SEM07\Data Analytics\Project 02\UI for Wind Model\tcn_model.onnx")
X_JSON  = Path(r"L:\E21\SEM07\Data Analytics\Project 02\UI for Wind Model\x_scaler.json")
Y_JSON  = Path(r"L:\E21\SEM07\Data Analytics\Project 02\UI for Wind Model\y_scaler.json")
DATETIME = "Time"
# FEATURES must match the 6 columns the X scaler and ONNX model were trained on
FEATURES = ['temperature_2m','relativehumidity_2m','dewpoint_2m','windspeed_10m','windspeed_100m',"Power"]
SEQ_LEN  = 24
TARGET = "Power" 

try:
    sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    INAME = sess.get_inputs()[0].name
    ONAME = sess.get_outputs()[0].name
except Exception as e:
    print(f"FATAL: Failed to load ONNX model. Error: {e}")  # an exception or exiting if files are essential and missing

def load_scaler_json(p):
    d = json.load(open(p,"r",encoding="utf-8"))
    mean  = np.array(d["mean"], dtype=float)
    scale = np.array(d["scale"], dtype=float)
    return mean, scale

try:
    X_MEAN, X_SCALE = load_scaler_json(X_JSON)
    Y_MEAN, Y_SCALE = load_scaler_json(Y_JSON)
except Exception as e:
    print(f"FATAL: Failed to load scalers. Error: {e}")

# Sanity checks variables 
X_DIM   = len(X_MEAN)           
MODEL_D = sess.get_inputs()[0].shape[-1] 


def x_transform(X):
    return (X - X_MEAN) / X_SCALE
def y_inverse(y):
    return y * Y_SCALE + Y_MEAN

def make_sequences(df):
    X = df[FEATURES].to_numpy(float)
    if len(X) < SEQ_LEN:
        return np.empty((0, SEQ_LEN, len(FEATURES))), []
    seq  = np.stack([X[i-SEQ_LEN:i] for i in range(SEQ_LEN, len(X)+1)], axis=0)
    tsts = [df.index[i-1] for i in range(SEQ_LEN, len(X)+1)] 
    return seq, tsts

def calculate_metrics(actual, yhat):
    """Calculates Mean Absolute Error, R2 Score, and Root Mean Square Error."""
    mae = mean_absolute_error(actual, yhat)
    r2 = r2_score(actual, yhat)
    rmse = np.sqrt(mean_squared_error(actual, yhat))
    return mae, r2, rmse


# HTML Templates 

CSS = """
<style>
  body{font-family:system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, 'Open Sans', 'Helvetica Neue', sans-serif;margin:24px;background-color:#f4f7f9}
  .container{display:flex; gap:20px; flex-wrap:wrap;}
  .card{border:1px solid #e0e0e0; border-radius:12px; padding:20px; margin-bottom:16px; background:#fff; flex: 1 1 450px; box-shadow: 0 4px 12px rgba(0,0,0,0.08);}
  .metric-grid{display:flex; justify-content:space-between; gap:10px; margin-bottom:20px; text-align:center;}
  .metric-box{padding:10px; border-radius:6px; background:#f0f7ff; border:1px solid #cce5ff; flex-grow:1;}
  .metric-value{font-size:1.5em; font-weight:700; color:#0056b3;}
  .metric-label{font-size:0.8em; color:#555;}

  /* DEFAULT RECTANGULAR BUTTON STYLE (for Download button) */
  button{
    padding:10px 18px;
    border-radius: 8px; /* Rectangular corners */
    border: none;
    background: #007bff; /* Default blue for download */
    color: #fff;
    cursor: pointer;
    font-weight: 600; 
    transition: background 0.2s;
  }
  button:hover{
    background: #0056b3;
  }
  
  /* 3D CIRCULAR BUTTON STYLE (for GO button) */
  .circular-button {
    position: relative; /* Crucial for positioning the indicator overlay */
    padding:12px 12px;
    border-radius:50%;
    border: none;
    background: #28a745;
    color: #fff;
    cursor: pointer;
    font-weight: 700;
    font-size: 1.2em;
    transition: all 0.2s;
    height: 60px;
    width: 60px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    text-transform: uppercase;
    z-index: 10; /* Ensure button content is above background */
    
    /* 3D/SHADOW EFFECT */
    box-shadow: 
      0 4px 8px rgba(0, 0, 0, 0.3),
      inset 0 0 10px rgba(255, 255, 255, 0.4);
    background-image: linear-gradient(145deg, #38c15a, #1e7e34);
  }
  
  /* Hover state: makes it look pressed/sunken */
  .circular-button:hover{
    background: #1e7e34;
    box-shadow: 
      0 2px 4px rgba(0, 0, 0, 0.4),
      inset 0 0 5px rgba(255, 255, 255, 0.3);
    transform: translateY(1px);
  }

  /* Focus state (important for accessibility) */
  button:focus {
    outline: 2px solid #0056b3;
    outline-offset: 2px;
  }
  
  .muted{color:#555; font-style:italic;}
  
  /* HTMX INDICATOR STYLES */
  /* Default: hidden */
  .htmx-indicator{display:none;} 
  /* On request: visible */
  .htmx-request .htmx-indicator{display:inline;}
  .htmx-request.card *{opacity: 0.5;}
  
  /* NEW: Spinning Circle Overlay */
  @keyframes spin {
      0% { transform: rotate(0deg); }
      100% { transform: rotate(360deg); }
  }

  /* Apply the spinning circle when the button is actively requesting */
  .htmx-request .circular-button .htmx-indicator {
      display: block; /* Make the indicator visible */
      position: absolute;
      top: 0;
      left: 0;
      width: 100%;
      height: 100%;
      border: 4px solid rgba(255, 255, 255, 0.3); /* Transparent white ring */
      border-top: 4px solid #fff; /* White spinner color */
      border-radius: 50%;
      animation: spin 1s linear infinite; /* Spin animation */
      z-index: 20; /* Ensure it covers the button */
      box-sizing: border-box; /* Include padding/border in width/height */
      
      /* Hide the text content if any */
      text-indent: -9999px; 
      overflow: hidden;
  }

  /* When the request is active, slightly dim the button content */
  .htmx-request .circular-button span:not(.htmx-indicator) {
      opacity: 0.7; 
  }

  /*  TIME DISPLAY */
  #current-time-container {
    position: absolute; 
    top: 10px;
    right: 10px;
    font-size: 1.1em;
    color: #333;
    padding: 5px 10px;
    background: #e9ecef;
    border-radius: 6px;
  }
</style>
"""


PAGE = f"""<!doctype html><html><head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<script src="https://unpkg.com/htmx.org@1.9.12"></script>
<title>Wind Power TCN Dashboard (ONNX)</title>
{CSS}
<script>
    // JavaScript function to update the time every second
    function updateTime() {{
        const now = new Date();
        const options = {{ 
            year: 'numeric', month: 'short', day: 'numeric', 
            hour: '2-digit', minute: '2-digit', second: '2-digit' 
        }};
        document.getElementById('current-time').textContent = now.toLocaleTimeString('en-US', options);
    }}

    // Update the time immediately and then every 1 second
    document.addEventListener('DOMContentLoaded', () => {{
        updateTime();
        setInterval(updateTime, 1000);
    }});
</script>
</head><body>

  <div id="current-time-container">
      Time: <span id="current-time"></span>
  </div>
  
  <h2>Wind Power TCN Prediction Dashboard</h2>
  
  <div class="container">
    <div class="card" style="flex: 1 1 100%;">
      
      <div style="display: flex; align-items: center; justify-content: space-between;">
          <h3>Upload Data (CSV format)</h3>
          <img src="/static/turbine.gif" alt="Turbine" style="height: 200px; border-radius: 80%;"> 
      </div>
      <form hx-post="/upload" hx-target="#results-area" hx-swap="innerHTML" enctype="multipart/form-data">
        <input type="file" name="csv" accept=".csv" required>
        <button type="submit" class="circular-button" style="margin-left: 20px;">
            GO
            <span class="htmx-indicator"></span>
        </button>
      </form>
      <p class="muted" style="margin-top:10px">
          The CSV must include the <strong>Time</strong> column and the <strong>6 features</strong> expected by the model.
      </p>
      
      <div id="results-area">
          <div id="pred" class="muted">Prediction chart and metrics will appear here after upload.</div>
      </div>
      
    </div>
  </div>
  
</body></html>"""

RESULTS_TEMPLATE = """{% if stamps %}

<div id="chart-area" style="margin-bottom: 20px;">
    {{ chart_html|safe }}
</div>

<h4 style="margin-top: 30px; margin-bottom: 15px;">Error Matrix</h4>
<div class="metric-grid">
    <div class="metric-box">
        <div class="metric-value">
            {% if has_actual %} {{ '%.4f'|format(mae) }} {% else %} N/A {% endif %}
        </div>
        <div class="metric-label">Mean Absolute Error (MAE)</div>
    </div>
    <div class="metric-box">
        <div class="metric-value">
            {% if has_actual %} {{ '%.4f'|format(rmse) }} {% else %} N/A {% endif %}
        </div>
        <div class="metric-label">Root Mean Square Error (RMSE)</div>
    </div>
    <div class="metric-box">
        <div class="metric-value">
            {% if has_actual %} {{ '%.4f'|format(r2) }} {% else %} N/A {% endif %}
        </div>
        <div class="metric-label">R² Score</div>
    </div>
</div>

<form action="/download" method="get" style="margin-top: 20px;">
  <button type="submit">Download predictions CSV</button>
</form>

{% else %}
<div class="muted">
    Data has too few rows (less than {{ seq_len }}) to form a sequence for prediction.
</div>
{% endif %}"""

_LAST_PRED = {"stamps": None, "y": None, "actual": None}

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # allow up to 50MB uploads

def hx_error_box(msg: str):
    # Error block 
    return render_template_string(
        "<div style='padding:15px;border:1px solid #f00;color:#900;background:#fee;border-radius:8px;'>"
        "<strong>Error:</strong> {{msg}}</div>", msg=msg
    )


@app.get("/")
def index():
    return render_template_string(PAGE)

@app.post("/upload")
def upload():
    f = request.files.get("csv")
    if not f or f.filename == "":
        return hx_error_box("No CSV file uploaded.")

    try:
        df = pd.read_csv(f)
    except Exception as e:
        return hx_error_box(f"Failed to read CSV: {e}")

    # Data Cleaning and Validation
    if DATETIME not in df.columns:
        return hx_error_box(f"Missing datetime column '{DATETIME}'. Found columns: {list(df.columns)}")

    df[DATETIME] = pd.to_datetime(df[DATETIME], errors="coerce")
    df = df.dropna(subset=[DATETIME]).sort_values(DATETIME).set_index(DATETIME)

    # Check feature columns
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        return hx_error_box(f"Missing required columns: {missing}. Found: {list(df.columns)}")

    # Sanity checks 
    if len(FEATURES) != X_DIM:
        return hx_error_box(f"FEATURES has {len(FEATURES)} items but X scaler expects {X_DIM}. Scaler/Model files are mismatched.")
    if MODEL_D != X_DIM:
        return hx_error_box(f"Model input size ({MODEL_D}) != scaler size ({X_DIM}). Export ONNX/Scalers from the same training setup.")
    
    # Sequence Creation and Scaling
    Xseq, stamps = make_sequences(df)

    if len(Xseq) == 0:
        # If no sequences, just return the warning
        return render_template_string(
            RESULTS_TEMPLATE, stamps=[], seq_len=SEQ_LEN
        )
    Xseq = x_transform(Xseq)

    # Run ONNX 
    try:
        y_scaled = sess.run([ONAME], {INAME: Xseq.astype(np.float32)})[0]
    except Exception as e:
        shape_e = f"ONNX inference failed (likely sequence shape error). Expected: (None, {SEQ_LEN}, {MODEL_D}). Got: {Xseq.shape}. Error: {e}"
        return hx_error_box(shape_e)
        
    if y_scaled.ndim == 2 and y_scaled.shape[1] == 1:
        y_scaled = y_scaled[:, 0]
    yhat = y_inverse(y_scaled.reshape(-1,1))[:,0]

    # For Actuals present
    has_actual = False
    actual = None
    mae, r2, rmse = None, None, None
    
    if TARGET in df.columns:
        actual_raw = df[TARGET].iloc[SEQ_LEN-1:].to_numpy(float)
        if len(actual_raw) == len(yhat):
            actual = actual_raw
            has_actual = True
            mae, r2, rmse = calculate_metrics(actual, yhat)
        
    # Plotly Chart Generation
    results_df = pd.DataFrame({
        DATETIME: pd.to_datetime(stamps),
    })
    if has_actual:
        results_df["Actual Power"] = actual
    results_df["Predicted Power"] = yhat
        
    fig = px.line(
        results_df, 
        x=DATETIME, 
        y=results_df.columns[1:], 
        title="Predicted vs. Actual Wind Power Generation",
        template="plotly_white"
    )
    # Set Predicted Power Color
    fig.update_traces(
        selector=dict(name='Predicted Power'), 
        line=dict(color="#4fe3c5", width=3) 
    )
    
    # Set Actual Power color
    fig.update_traces(
        selector=dict(name='Actual Power'), 
        line=dict(color="#e9206a", width=2) 
    )
    # ----------------------------------

    fig.update_layout(
        yaxis_title="Power (MW)", 
        xaxis_title="Time", 
        margin=dict(l=20, r=20, t=60, b=20), 
        title={
            'text': "Wind Power Generation: Predicted vs. Actual",
            'y': 0.95,
            'x': 0.5,
            'xanchor': 'center',
            'yanchor': 'top',
            'font': {
                'size': 20, 
                'color': '#0056b3',
                'family': 'Arial, sans-serif',
                'weight': 'bold'
            }
        }
    )
    chart_html = fig.to_html(full_html=False, include_plotlyjs='cdn', div_id='power-chart')
    
    fig.update_layout(
        yaxis_title="Power (MW)", 
        xaxis_title="Time", 
        margin=dict(l=20, r=20, t=40, b=20)
    )
    chart_html = fig.to_html(full_html=False, include_plotlyjs='cdn', div_id='power-chart')


    # Cache and Render
    _LAST_PRED["stamps"] = stamps
    _LAST_PRED["y"]      = yhat
    _LAST_PRED["actual"] = actual if has_actual else None

    prediction_html = render_template_string(
        RESULTS_TEMPLATE, 
        stamps=stamps, yhat=yhat,
        actual=actual if has_actual else [],
        has_actual=has_actual, seq_len=SEQ_LEN,
        mae=mae, r2=r2, rmse=rmse,
        chart_html=chart_html
    )
    
    return prediction_html

@app.get("/download")
def download():
    stamps = _LAST_PRED["stamps"]
    y      = _LAST_PRED["y"]
    actual = _LAST_PRED["actual"]
    if stamps is None or y is None:
        abort(400, "No predictions yet in this session.")
    out = pd.DataFrame({"timestamp": stamps, "y_pred": y})
    if actual is not None:
        out["y_actual"] = actual
    b = io.BytesIO(out.to_csv(index=False).encode("utf-8"))
    return send_file(b, mimetype="text/csv", as_attachment=True, download_name="tcn_predictions.csv")

if __name__ == "__main__":
    app.run(debug=True)