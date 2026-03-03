import streamlit as st
import joblib
import numpy as np
import pandas as pd
import time

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG  (must be first Streamlit call)
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Marketing Campaign Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# MODEL LOADER
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource
def load_model():
    try:
        model = joblib.load("model.pkl")
        feature_columns = joblib.load("feature_columns.pkl")
        return model, feature_columns
    except Exception as e:
        st.error(f"⚠️ Model file not found: {e}")
        return None, None

model, feature_columns = load_model()

# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE  – prediction history
# ══════════════════════════════════════════════════════════════════════════════
if "history" not in st.session_state:
    st.session_state.history = []   # list of dicts

# ══════════════════════════════════════════════════════════════════════════════
# GLOBAL CSS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;600;700;900&family=Share+Tech+Mono&display=swap');

/* ── Base ── */
html, body, [class*="css"], .stApp {
    background: #06080f !important;
    color: #b8d4f0 !important;
    font-family: 'Share Tech Mono', monospace !important;
}

/* ── Animated background grid ── */
.stApp::after {
    content: '';
    position: fixed; top: 0; left: 0; width: 100%; height: 100%;
    background-image:
        linear-gradient(rgba(0,180,255,0.025) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0,180,255,0.025) 1px, transparent 1px);
    background-size: 55px 55px;
    animation: gridPulse 10s ease-in-out infinite;
    z-index: 0; pointer-events: none;
}
.stApp::before {
    content: '';
    position: fixed; top: 0; left: 0; width: 100%; height: 100%;
    background:
        radial-gradient(ellipse at 15% 40%, rgba(0,180,255,0.07) 0%, transparent 55%),
        radial-gradient(ellipse at 85% 15%, rgba(0,255,160,0.045) 0%, transparent 50%),
        radial-gradient(ellipse at 65% 85%, rgba(255,80,140,0.035) 0%, transparent 50%);
    z-index: 0; pointer-events: none;
}
@keyframes gridPulse { 0%,100%{opacity:.4} 50%{opacity:1} }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#040c1a 0%,#020810 100%) !important;
    border-right: 1px solid rgba(0,180,255,0.18) !important;
    box-shadow: 4px 0 30px rgba(0,180,255,0.07) !important;
}
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p {
    color: #6ec6ff !important;
    font-size: 0.72rem !important;
    letter-spacing: 1.2px !important;
    text-transform: uppercase !important;
}
[data-testid="stSidebar"] input {
    background: rgba(0,18,38,0.85) !important;
    color: #00e5ff !important;
    border: 1px solid rgba(0,180,255,0.25) !important;
    font-family: 'Share Tech Mono', monospace !important;
}
[data-baseweb="select"] > div {
    background: #04101f !important;
    border: 1px solid rgba(0,180,255,0.28) !important;
    color: #00e5ff !important;
}
/* Slider track */
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
    background: #00e5ff !important;
    box-shadow: 0 0 10px rgba(0,229,255,0.7) !important;
}
/* Sidebar predict button */
[data-testid="stSidebar"] .stButton > button {
    width: 100% !important;
    background: linear-gradient(135deg,#00e5ff 0%,#0088bb 60%,#005577 100%) !important;
    color: #000 !important;
    font-family: 'Orbitron', sans-serif !important;
    font-weight: 700 !important; font-size: 0.85rem !important;
    letter-spacing: 3px !important; border: none !important;
    border-radius: 5px !important; padding: 0.8rem !important;
    box-shadow: 0 0 25px rgba(0,229,255,0.45) !important;
    margin-top: 0.5rem !important; text-transform: uppercase !important;
    transition: all 0.25s !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 0 45px rgba(0,229,255,0.75), 0 8px 20px rgba(0,0,0,0.4) !important;
}

/* ── Main block ── */
.main .block-container { padding: 1.8rem 2.5rem !important; max-width: 1280px !important; }

/* ── Tabs ── */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 1px solid rgba(0,180,255,0.18) !important;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
    font-family: 'Orbitron', sans-serif !important;
    font-size: 0.65rem !important; letter-spacing: 2px !important;
    color: #5ab8d8 !important; background: transparent !important;
    border: none !important; padding: 0.6rem 1.4rem !important;
    text-transform: uppercase !important;
}
[data-testid="stTabs"] [aria-selected="true"] {
    color: #00e5ff !important;
    border-bottom: 2px solid #00e5ff !important;
    text-shadow: 0 0 12px rgba(0,229,255,0.55) !important;
}

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: rgba(0,180,255,0.045) !important;
    border: 1px solid rgba(0,180,255,0.18) !important;
    border-radius: 8px !important; padding: 0.9rem !important;
}
[data-testid="stMetricLabel"] {
    color: #6ec6ff !important; font-size: 0.65rem !important;
    letter-spacing: 1.2px !important; text-transform: uppercase !important;
}
[data-testid="stMetricValue"] {
    color: #00e5ff !important;
    font-family: 'Orbitron', sans-serif !important;
    font-size: 1.6rem !important;
    text-shadow: 0 0 18px rgba(0,229,255,0.55) !important;
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] { border: 1px solid rgba(0,180,255,0.15) !important; border-radius: 8px !important; }

/* ── Expander ── */
[data-testid="stExpander"] {
    background: rgba(0,180,255,0.03) !important;
    border: 1px solid rgba(0,180,255,0.13) !important; border-radius: 8px !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: #06080f; }
::-webkit-scrollbar-thumb { background: rgba(0,180,255,0.28); border-radius: 3px; }

/* ── Clear-history button (main area) ── */
.stButton > button.clear-btn {
    background: rgba(255,60,80,0.1) !important;
    border: 1px solid rgba(255,60,80,0.35) !important;
    color: #ff6688 !important;
}

/* ── Tooltip helper ── */
[data-testid="stTooltipIcon"] { color: #00e5ff !important; }

/* ── Pulse animation for idle icon ── */
@keyframes pulseFade { 0%,100%{opacity:.5;transform:scale(1)} 50%{opacity:1;transform:scale(1.05)} }
.pulse-icon { animation: pulseFade 2.4s ease-in-out infinite; display:inline-block; }

/* ── Animated score fill ── */
@keyframes fillBar {
    from { width: 0%; }
}
.animated-bar { animation: fillBar 1.1s cubic-bezier(.22,.61,.36,1) forwards; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# HELPER UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def build_input_row(age, balance, duration, campaign, previous,
                    job, marital, education, default_credit,
                    housing, loan, contact, month, poutcome):
    """
    Build a single-row DataFrame that exactly matches the columns produced
    during training (pd.get_dummies with drop_first=True on all object cols).
    """
    raw = {
        'age':       age,
        'balance':   balance,
        'duration':  duration,
        'campaign':  campaign,
        'previous':  previous,
        'day':       15,          # neutral default — not exposed in UI
        'job':       job,
        'marital':   marital,
        'education': education,
        'default':   default_credit,
        'housing':   housing,
        'loan':      loan,
        'contact':   contact,
        'month':     month,
        'poutcome':  poutcome,
    }
    df_row  = pd.DataFrame([raw])
    cat_cols = df_row.select_dtypes(include='object').columns
    df_enc  = pd.get_dummies(df_row, columns=cat_cols, drop_first=True)

    # Align to the exact columns seen at training time
    df_aligned = df_enc.reindex(columns=feature_columns, fill_value=0)
    return df_aligned


def run_prediction(input_df):
    pred  = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0][1]
    return int(pred), float(proba)


def safe_val(val, default):
    return default if val is None else val


def score_label(pct, pred):
    if pred == 1:
        if pct >= 75: return "PRIORITY TARGET", "#00ff88"
        if pct >= 55: return "STRONG PROSPECT", "#7ecfff"
        return "WARM LEAD", "#ffcc44"
    else:
        if pct < 20:  return "LOW PRIORITY",    "#ff4466"
        return "BORDERLINE",       "#ffaa33"


def donut_svg(pct, color):
    r, cx, cy, sw = 54, 64, 64, 12
    circ = 2 * 3.14159 * r
    dash = pct / 100 * circ
    gap  = circ - dash
    return f"""
    <svg width="128" height="128" viewBox="0 0 128 128">
      <circle cx="{cx}" cy="{cy}" r="{r}" fill="none"
              stroke="rgba(255,255,255,0.06)" stroke-width="{sw}"/>
      <circle cx="{cx}" cy="{cy}" r="{r}" fill="none"
              stroke="{color}" stroke-width="{sw}"
              stroke-dasharray="{dash:.1f} {gap:.1f}"
              stroke-dashoffset="{circ/4:.1f}"
              stroke-linecap="round"
              style="filter:drop-shadow(0 0 6px {color});"/>
      <text x="{cx}" y="{cy+6}" text-anchor="middle"
            fill="{color}" font-family="Orbitron,sans-serif"
            font-size="18" font-weight="700">{pct:.0f}%</text>
    </svg>"""

# ══════════════════════════════════════════════════════════════════════════════
# HERO HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style="
    background:linear-gradient(135deg,rgba(0,229,255,0.07) 0%,rgba(0,100,160,0.04) 60%,rgba(0,30,80,0.07) 100%);
    border:1px solid rgba(0,229,255,0.18); border-radius:14px;
    padding:2.2rem 2.8rem; margin-bottom:1.8rem; position:relative; overflow:hidden;">
  <!-- corner brackets -->
  <div style="position:absolute;top:0;left:0;width:36px;height:36px;border-top:2px solid #00e5ff;border-left:2px solid #00e5ff;border-radius:14px 0 0 0;"></div>
  <div style="position:absolute;top:0;right:0;width:36px;height:36px;border-top:2px solid #00e5ff;border-right:2px solid #00e5ff;border-radius:0 14px 0 0;"></div>
  <div style="position:absolute;bottom:0;left:0;width:36px;height:36px;border-bottom:2px solid #00e5ff;border-left:2px solid #00e5ff;border-radius:0 0 0 14px;"></div>
  <div style="position:absolute;bottom:0;right:0;width:36px;height:36px;border-bottom:2px solid #00e5ff;border-right:2px solid #00e5ff;border-radius:0 0 14px 0;"></div>
  <!-- bg image -->
  <div style="position:absolute;top:0;left:0;right:0;bottom:0;
    background-image:url('https://images.unsplash.com/photo-1504868584819-f8e8b4b6d7e3?w=1400&q=70');
    background-size:cover;background-position:center;opacity:0.06;border-radius:14px;"></div>
  <div style="position:relative;z-index:1;display:flex;align-items:center;gap:1.6rem;">
    <div style="font-size:3.2rem;">📊</div>
    <div>
      <div style="font-family:'Orbitron',sans-serif;font-size:1.9rem;font-weight:900;color:#00e5ff;
                  text-shadow:0 0 28px rgba(0,229,255,0.55),0 0 60px rgba(0,229,255,0.2);letter-spacing:3px;">
        Marketing Campaign Prediction
      </div>
      <div style="font-size:0.78rem;color:#6ec6ff;letter-spacing:3px;margin-top:0.4rem;text-transform:uppercase;">
        ▸ ML-Powered Customer Subscription Intelligence
      </div>
      <div style="display:flex;gap:1.2rem;margin-top:1rem;flex-wrap:wrap;">
        <span style="background:rgba(0,255,136,0.1);border:1px solid rgba(0,255,136,0.3);color:#00ff88;
                     padding:0.25rem 0.75rem;border-radius:4px;font-size:0.6rem;letter-spacing:2px;">● SYSTEM ONLINE</span>
        <span style="background:rgba(0,180,255,0.1);border:1px solid rgba(0,180,255,0.3);color:#7ecfff;
                     padding:0.25rem 0.75rem;border-radius:4px;font-size:0.6rem;letter-spacing:2px;">◈ MODEL READY</span>
        <span style="background:rgba(255,180,0,0.1);border:1px solid rgba(255,180,0,0.3);color:#ffcc44;
                     padding:0.25rem 0.75rem;border-radius:4px;font-size:0.6rem;letter-spacing:2px;">↯ LIVE INFERENCE</span>
        <span style="background:rgba(180,80,255,0.1);border:1px solid rgba(180,80,255,0.3);color:#cc88ff;
                     padding:0.25rem 0.75rem;border-radius:4px;font-size:0.6rem;letter-spacing:2px;">✦ WHAT-IF ANALYSIS</span>
      </div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR  – customer parameters
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding-bottom:0.8rem;">
      <div style="font-family:'Orbitron',sans-serif;font-size:0.95rem;font-weight:700;color:#00e5ff;
                  text-shadow:0 0 14px rgba(0,229,255,0.5);letter-spacing:3px;">⚙ CUSTOMER PROFILE</div>
      <div style="font-size:0.58rem;color:#5ab8d8;letter-spacing:2px;margin-top:0.25rem;">CONFIGURE PARAMETERS</div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    # ── Section: Demographics
    st.markdown('<p style="font-size:0.6rem;color:#00e5ff;letter-spacing:2px;margin:0;">◈ DEMOGRAPHICS</p>', unsafe_allow_html=True)
    age     = st.slider("Age", 18, 100, 35, help="Customer age in years")
    balance = st.slider("Account Balance (€)", -10000, 100000, 1500, step=100, help="Average yearly balance in euros")

    # ── Section: Campaign
    st.markdown('<p style="font-size:0.6rem;color:#00e5ff;letter-spacing:2px;margin-top:0.6rem;">◈ CAMPAIGN DETAILS</p>', unsafe_allow_html=True)
    duration = st.slider("Call Duration (sec)", 0, 5000, 250, step=10, help="Last contact duration in seconds")
    campaign = st.slider("Contacts This Campaign", 1, 50, 2, help="Number of contacts during this campaign")
    previous = st.slider("Previous Campaign Contacts", 0, 50, 0, help="Contacts before this campaign")

    # ── Section: Financial flags
    st.markdown('<p style="font-size:0.6rem;color:#00e5ff;letter-spacing:2px;margin-top:0.6rem;">◈ FINANCIAL FLAGS</p>', unsafe_allow_html=True)
    housing = st.selectbox("Housing Loan",   ["no", "yes"])
    loan    = st.selectbox("Personal Loan",  ["no", "yes"])
    contact = st.selectbox("Contact Method", ["cellular", "telephone"])

    # ── Section: Customer Info
    st.markdown('<p style="font-size:0.6rem;color:#00e5ff;letter-spacing:2px;margin-top:0.6rem;">◈ CUSTOMER INFO</p>', unsafe_allow_html=True)
    job = st.selectbox("Job", [
        "admin.", "blue-collar", "entrepreneur", "housemaid",
        "management", "retired", "self-employed", "services",
        "student", "technician", "unemployed", "unknown"
    ])
    marital   = st.selectbox("Marital Status",  ["married", "single", "divorced"])
    education = st.selectbox("Education",        ["secondary", "tertiary", "primary", "unknown"])
    default_credit = st.selectbox("Credit Default", ["no", "yes"])

    # ── Section: Campaign Context
    st.markdown('<p style="font-size:0.6rem;color:#00e5ff;letter-spacing:2px;margin-top:0.6rem;">◈ CAMPAIGN CONTEXT</p>', unsafe_allow_html=True)
    month = st.selectbox("Last Contact Month", [
        "jan","feb","mar","apr","may","jun",
        "jul","aug","sep","oct","nov","dec"
    ])
    poutcome = st.selectbox("Previous Outcome", ["unknown", "failure", "other", "success"])

    st.divider()
    predict_btn = st.button("⚡  PREDICT NOW", use_container_width=True)

    # Live score preview in sidebar
    st.markdown('<p style="font-size:0.6rem;color:#00e5ff;letter-spacing:2px;margin-top:0.6rem;">◈ LIVE SCORE PREVIEW</p>', unsafe_allow_html=True)
    if model and feature_columns:
        _input_df = build_input_row(
            safe_val(age, 35), safe_val(balance, 0), safe_val(duration, 0),
            safe_val(campaign, 1), safe_val(previous, 0),
            job, marital, education, default_credit,
            housing, loan, contact, month, poutcome
        )
        _pred, _proba = run_prediction(_input_df)
        _pct   = _proba * 100
        _color = "#00ff88" if _pred == 1 else "#ff4466"
        _lbl, _ = score_label(_pct, _pred)
        st.markdown(f"""
        <div style="background:rgba(0,0,0,0.3);border:1px solid {_color}44;border-radius:8px;
                    padding:0.8rem;text-align:center;margin-bottom:0.5rem;">
          <div style="font-size:1.6rem;font-family:'Orbitron',sans-serif;color:{_color};
                      text-shadow:0 0 16px {_color}88;">{_pct:.1f}%</div>
          <div style="font-size:0.6rem;color:{_color}99;letter-spacing:2px;margin-top:0.2rem;">{_lbl}</div>
          <div style="background:rgba(255,255,255,0.05);border-radius:4px;height:6px;margin-top:0.6rem;overflow:hidden;">
            <div style="width:{_pct:.1f}%;height:100%;background:{_color};border-radius:4px;
                        box-shadow:0 0 8px {_color}88;"></div>
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("Model not loaded")

# ══════════════════════════════════════════════════════════════════════════════
# SAFE VALUES for main logic
# ══════════════════════════════════════════════════════════════════════════════
age      = safe_val(age, 35)
balance  = safe_val(balance, 0)
duration = safe_val(duration, 0)
campaign = safe_val(campaign, 1)
previous = safe_val(previous, 0)

# ══════════════════════════════════════════════════════════════════════════════
# MAIN TABS
# ══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "⚡  PREDICT",
    "📊  FEATURE ANALYSIS",
    "🔁  WHAT-IF SIMULATOR",
    "📋  PREDICTION HISTORY",
    "ℹ️   ABOUT",
])

# ────────────────────────────────────────────────────────────────────────────
# TAB 1  — PREDICTION
# ────────────────────────────────────────────────────────────────────────────
with tab1:
    if not predict_btn:
        # ── idle state
        col_idle, col_snap = st.columns([1, 2])
        with col_idle:
            st.markdown("""
            <div style="background:rgba(0,180,255,0.03);border:1px dashed rgba(0,180,255,0.2);
                        border-radius:10px;padding:2.5rem 1.5rem;text-align:center;margin-top:0.5rem;">
              <div class="pulse-icon" style="font-size:3.5rem;">🎯</div>
              <div style="font-family:'Orbitron',sans-serif;color:#00e5ff;font-size:0.8rem;
                          letter-spacing:3px;margin-top:1rem;">READY TO ANALYSE</div>
              <div style="color:#6ec6ff;font-size:0.72rem;margin-top:0.5rem;line-height:1.6;">
                Adjust sliders in the sidebar<br>and press ⚡ PREDICT NOW
              </div>
            </div>
            """, unsafe_allow_html=True)
        with col_snap:
            st.markdown('<div style="font-family:Orbitron,sans-serif;color:#00e5ff;font-size:0.65rem;letter-spacing:3px;margin-bottom:0.8rem;">◈ CURRENT INPUT SNAPSHOT</div>', unsafe_allow_html=True)
            r1c1, r1c2, r1c3, r1c4 = st.columns(4)
            r1c1.metric("Age", f"{age} yrs")
            r1c2.metric("Balance", f"€{balance:,}")
            r1c3.metric("Call Duration", f"{duration}s")
            r1c4.metric("Campaign Contacts", campaign)
            r2c1, r2c2, r2c3, r2c4 = st.columns(4)
            r2c1.metric("Prev. Contacts", previous)
            r2c2.metric("Housing Loan", housing.upper())
            r2c3.metric("Personal Loan", loan.upper())
            r2c4.metric("Contact Method", contact.upper())

            # quick-look probability bar (always live)
            if model and feature_columns:
                _input_df = build_input_row(
                    age, balance, duration, campaign, previous,
                    job, marital, education, default_credit,
                    housing, loan, contact, month, poutcome
                )
                prd, prb = run_prediction(_input_df)
                pct_live = prb * 100
                col_live = "#00ff88" if prd == 1 else "#ff4466"
                st.markdown(f"""
                <div style="margin-top:1.2rem;">
                  <div style="display:flex;justify-content:space-between;margin-bottom:0.4rem;">
                    <span style="font-size:0.65rem;color:#6ec6ff;letter-spacing:1px;">SUBSCRIPTION PROBABILITY</span>
                    <span style="font-size:0.65rem;color:{col_live};font-weight:bold;">{pct_live:.1f}%</span>
                  </div>
                  <div style="background:rgba(255,255,255,0.05);border-radius:6px;height:14px;overflow:hidden;">
                    <div class="animated-bar" style="width:{pct_live:.1f}%;height:100%;
                         background:linear-gradient(90deg,{col_live}55,{col_live});
                         box-shadow:0 0 14px {col_live}88;border-radius:6px;"></div>
                  </div>
                </div>
                """, unsafe_allow_html=True)
    else:
        # ── run prediction
        if model is None or feature_columns is None:
            st.error("🚨 **model.pkl** or **feature_columns.pkl** not found. Place both files in the same directory.")
        else:
            with st.spinner("Running inference..."):
                time.sleep(0.9)

            input_df = build_input_row(
                age, balance, duration, campaign, previous,
                job, marital, education, default_credit,
                housing, loan, contact, month, poutcome
            )
            pred, proba = run_prediction(input_df)
            pct   = proba * 100
            conf  = proba if pred == 1 else (1 - proba)
            lbl, accent = score_label(pct, pred)

            # save to history
            st.session_state.history.append({
                "Age": age, "Balance": balance, "Duration": duration,
                "Campaign": campaign, "Previous": previous,
                "Job": job, "Marital": marital, "Education": education,
                "Housing": housing, "Loan": loan, "Contact": contact,
                "Month": month, "Poutcome": poutcome,
                "Prediction": "Subscribe ✅" if pred == 1 else "No Subscribe ❌",
                "Probability": f"{pct:.1f}%",
                "Verdict": lbl,
            })

            # ── result layout: donut + info
            res_col1, res_col2 = st.columns([1, 2])

            with res_col1:
                donut_color = "#00ff88" if pred == 1 else "#ff4466"
                result_icon = "✅" if pred == 1 else "❌"
                st.markdown(f"""
                <div style="
                    background:linear-gradient(135deg,
                        {'rgba(0,255,120,0.10)' if pred==1 else 'rgba(255,60,80,0.10)'} 0%,
                        rgba(0,0,0,0.3) 100%);
                    border:1px solid {donut_color}55;border-radius:14px;
                    padding:2rem 1rem;text-align:center;
                    box-shadow:0 0 40px {donut_color}18;">
                  <div style="font-size:2.8rem;">{result_icon}</div>
                  <div style="font-family:'Orbitron',sans-serif;font-size:1.1rem;font-weight:900;
                              color:{donut_color};text-shadow:0 0 20px {donut_color}99;
                              letter-spacing:3px;margin-top:0.5rem;">
                    {'WILL SUBSCRIBE' if pred==1 else 'WON\'T SUBSCRIBE'}
                  </div>
                  <div style="margin-top:1.2rem;">{donut_svg(pct, donut_color)}</div>
                  <div style="font-size:0.6rem;color:{donut_color}88;letter-spacing:2px;margin-top:0.3rem;">
                    SUBSCRIPTION PROBABILITY
                  </div>
                </div>
                """, unsafe_allow_html=True)

            with res_col2:
                # metric row
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Sub. Probability", f"{pct:.1f}%")
                m2.metric("Non-sub. Probability", f"{100-pct:.1f}%")
                m3.metric("Model Confidence", f"{conf*100:.1f}%")
                m4.metric("Verdict", lbl)

                # animated prob bar
                st.markdown(f"""
                <div style="margin-top:1.2rem;margin-bottom:1rem;">
                  <div style="display:flex;justify-content:space-between;margin-bottom:0.4rem;">
                    <span style="font-size:0.6rem;color:#6ec6ff;letter-spacing:1px;">SUBSCRIPTION PROBABILITY GAUGE</span>
                    <span style="font-size:0.6rem;color:{accent};">{pct:.1f}%</span>
                  </div>
                  <div style="background:rgba(255,255,255,0.04);border-radius:8px;height:18px;
                              border:1px solid rgba(255,255,255,0.07);overflow:hidden;">
                    <div class="animated-bar" style="width:{pct:.1f}%;height:100%;
                         background:linear-gradient(90deg,{accent}44,{accent});
                         box-shadow:0 0 18px {accent}88;border-radius:8px;"></div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

                # recommendation card
                if pred == 1:
                    if pct >= 75:
                        rec_icon, rec_text, rec_c = "🔥", "PRIORITY TARGET — Extremely high likelihood. Assign a senior sales agent immediately and schedule a callback within 2 hours.", "#00ff88"
                    elif pct >= 55:
                        rec_icon, rec_text, rec_c = "✅", "STRONG PROSPECT — Good conversion odds. Schedule a follow-up call within 24 hours and personalise the offer.", "#7ecfff"
                    else:
                        rec_icon, rec_text, rec_c = "⚠️", "WARM LEAD — Moderate probability. Include in the nurture campaign and monitor engagement.", "#ffcc44"
                else:
                    if pct < 20:
                        rec_icon, rec_text, rec_c = "🚫", "LOW PRIORITY — Very unlikely to convert. Deprioritise or exclude from current campaign round.", "#ff4466"
                    else:
                        rec_icon, rec_text, rec_c = "⚠️", "BORDERLINE CASE — Slight lean toward non-conversion. Consider A/B testing a different approach.", "#ffaa33"

                st.markdown(f"""
                <div style="background:rgba(0,0,0,0.28);border-left:3px solid {rec_c};
                            border-radius:0 8px 8px 0;padding:1rem 1.3rem;">
                  <div style="font-family:'Orbitron',sans-serif;font-size:0.55rem;letter-spacing:3px;
                              color:{rec_c};margin-bottom:0.4rem;">◈ AI RECOMMENDATION</div>
                  <div style="color:#c8d6e8;font-size:0.82rem;line-height:1.6;">
                    {rec_icon} {rec_text}
                  </div>
                </div>
                """, unsafe_allow_html=True)

                # input summary expander
                with st.expander("🔍 View full input summary"):
                    sum_c1, sum_c2 = st.columns(2)
                    with sum_c1:
                        st.markdown(f"**Age:** {age} yrs  \n**Balance:** €{balance:,}  \n**Call Duration:** {duration}s  \n**Campaign Contacts:** {campaign}  \n**Job:** {job.upper()}  \n**Marital:** {marital.upper()}  \n**Education:** {education.upper()}")
                    with sum_c2:
                        st.markdown(f"**Previous Contacts:** {previous}  \n**Housing Loan:** {housing.upper()}  \n**Personal Loan:** {loan.upper()}  \n**Contact Method:** {contact.upper()}  \n**Month:** {month.upper()}  \n**Prev. Outcome:** {poutcome.upper()}  \n**Credit Default:** {default_credit.upper()}")

# ────────────────────────────────────────────────────────────────────────────
# TAB 2  — FEATURE ANALYSIS
# ────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown('<div style="font-family:Orbitron,sans-serif;color:#00e5ff;font-size:0.65rem;letter-spacing:3px;margin-bottom:1.2rem;">◈ NUMERIC FEATURE OVERVIEW</div>', unsafe_allow_html=True)

    numeric_data = [
        ("Age", age, 18, 100, "yrs"),
        ("Account Balance", balance, -10000, 100000, "€"),
        ("Call Duration", duration, 0, 5000, "s"),
        ("Campaign Contacts", campaign, 1, 50, ""),
        ("Previous Contacts", previous, 0, 50, ""),
    ]
    for fname, val, fmin, fmax, unit in numeric_data:
        norm  = max(0.0, min(1.0, (val - fmin) / (fmax - fmin) if fmax != fmin else 0))
        pb    = norm * 100
        bc    = "#00ff88" if norm > 0.66 else ("#ffcc44" if norm > 0.33 else "#ff6688")
        display_val = f"€{val:,}" if unit == "€" else f"{val:,}{unit}"
        st.markdown(f"""
        <div style="margin-bottom:1.1rem;">
          <div style="display:flex;justify-content:space-between;margin-bottom:0.28rem;">
            <span style="font-size:0.68rem;color:#6ec6ff;letter-spacing:1px;text-transform:uppercase;">{fname}</span>
            <span style="font-size:0.68rem;color:{bc};font-weight:bold;">{display_val}</span>
          </div>
          <div style="background:rgba(255,255,255,0.04);border-radius:4px;height:9px;overflow:hidden;">
            <div class="animated-bar" style="width:{pb:.1f}%;height:100%;
                 background:linear-gradient(90deg,{bc}55,{bc});
                 box-shadow:0 0 7px {bc}55;border-radius:4px;"></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div style="font-family:Orbitron,sans-serif;color:#00e5ff;font-size:0.65rem;letter-spacing:3px;margin-bottom:0.9rem;">◈ CATEGORICAL FLAGS</div>', unsafe_allow_html=True)
    fc1, fc2, fc3 = st.columns(3)
    for col, flabel, fval, pos_val, c_pos, c_neg in [
        (fc1, "Housing Loan",   housing, "yes", "#00ff88", "#ff6688"),
        (fc2, "Personal Loan",  loan,    "yes", "#00ff88", "#ff6688"),
        (fc3, "Contact Method", contact, "cellular", "#00e5ff", "#ffcc44"),
    ]:
        fc = c_pos if fval == pos_val else c_neg
        col.markdown(f"""
        <div style="background:rgba(0,180,255,0.03);border:1px solid rgba(0,180,255,0.13);
                    border-radius:8px;padding:1.1rem;text-align:center;">
          <div style="font-size:0.58rem;color:#6ec6ff;letter-spacing:2px;text-transform:uppercase;margin-bottom:0.5rem;">{flabel}</div>
          <div style="font-family:'Orbitron',sans-serif;font-size:1rem;color:{fc};text-shadow:0 0 10px {fc}55;">{fval.upper()}</div>
        </div>
        """, unsafe_allow_html=True)

    # Extra categorical flags row
    st.markdown("<br>", unsafe_allow_html=True)
    fc4, fc5, fc6 = st.columns(3)
    for col, flabel, fval, pos_val, c_pos, c_neg in [
        (fc4, "Job",            job,           "management",  "#00e5ff", "#7ecfff"),
        (fc5, "Prev. Outcome",  poutcome,      "success",     "#00ff88", "#ffcc44"),
        (fc6, "Credit Default", default_credit,"no",          "#00ff88", "#ff6688"),
    ]:
        fc = c_pos if fval == pos_val else c_neg
        col.markdown(f"""
        <div style="background:rgba(0,180,255,0.03);border:1px solid rgba(0,180,255,0.13);
                    border-radius:8px;padding:1.1rem;text-align:center;">
          <div style="font-size:0.58rem;color:#6ec6ff;letter-spacing:2px;text-transform:uppercase;margin-bottom:0.5rem;">{flabel}</div>
          <div style="font-family:'Orbitron',sans-serif;font-size:1rem;color:{fc};text-shadow:0 0 10px {fc}55;">{fval.upper()}</div>
        </div>
        """, unsafe_allow_html=True)

    # Risk signals
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div style="font-family:Orbitron,sans-serif;color:#00e5ff;font-size:0.65rem;letter-spacing:3px;margin-bottom:0.9rem;">◈ INTELLIGENT RISK SIGNALS</div>', unsafe_allow_html=True)
    signals = []
    if duration > 300:  signals.append(("🟢", "Long call duration → strong engagement indicator",         "#00ff88"))
    if duration < 60:   signals.append(("🔴", "Very short call → customer likely disengaged",            "#ff4466"))
    if balance > 5000:  signals.append(("🟢", "High balance → financially stable profile",               "#00ff88"))
    if balance < 0:     signals.append(("🔴", "Negative balance → potential financial risk",             "#ff4466"))
    if campaign > 5:    signals.append(("🟡", "Many campaign contacts → risk of contact fatigue",        "#ffcc44"))
    if previous > 0:    signals.append(("🟢", "Prior contact history → warmer, known lead",             "#00ff88"))
    if housing == "yes" and loan == "yes": signals.append(("🔴", "Dual loan burden → high financial commitment","#ff4466"))
    if contact == "cellular": signals.append(("🟢", "Cellular contact → typically higher response rates", "#00ff88"))
    if age < 30:        signals.append(("🟡", "Young customer → may need educational approach",          "#ffcc44"))
    if age > 60:        signals.append(("🟢", "Older customer → often higher term-deposit interest",     "#00ff88"))
    if poutcome == "success": signals.append(("🟢", "Previous campaign success → strong re-conversion potential", "#00ff88"))
    if poutcome == "failure": signals.append(("🔴", "Previous campaign failed → approach with fresh angle", "#ff4466"))
    if default_credit == "yes": signals.append(("🔴", "Credit default on record → higher financial risk", "#ff4466"))
    if job in ["retired", "student"]: signals.append(("🟡", f"Job type '{job}' → may have specific financial needs", "#ffcc44"))
    if not signals:     signals.append(("🔵", "No notable risk signals for this profile",                "#7ecfff"))
    for icon, msg, color in signals:
        st.markdown(f"""
        <div style="display:flex;align-items:center;gap:0.8rem;margin-bottom:0.5rem;
                    background:rgba(0,0,0,0.22);border-radius:6px;padding:0.65rem 1rem;
                    border-left:2px solid {color};">
          <span>{icon}</span>
          <span style="font-size:0.76rem;color:#c8d6e8;">{msg}</span>
        </div>
        """, unsafe_allow_html=True)

# ────────────────────────────────────────────────────────────────────────────
# TAB 3  — WHAT-IF SIMULATOR
# ────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown("""
    <div style="font-family:Orbitron,sans-serif;color:#00e5ff;font-size:0.65rem;letter-spacing:3px;margin-bottom:0.5rem;">◈ WHAT-IF SENSITIVITY SIMULATOR</div>
    <div style="color:#6ec6ff;font-size:0.75rem;margin-bottom:1.2rem;">
        Sweep a single parameter across its full range and see how the subscription probability changes.
    </div>
    """, unsafe_allow_html=True)

    if model is None or feature_columns is None:
        st.warning("Model not loaded — cannot run simulation.")
    else:
        sim_col1, sim_col2 = st.columns([1, 2])
        with sim_col1:
            sweep_param = st.selectbox("Parameter to sweep", [
                "Age", "Balance", "Call Duration", "Campaign Contacts", "Previous Contacts"
            ])
            sweep_steps = st.slider("Resolution (steps)", 10, 80, 40)
            st.markdown('<div style="margin-top:0.5rem;font-size:0.6rem;color:#6ec6ff;letter-spacing:1px;">Fixed values from sidebar sliders are used for all other parameters.</div>', unsafe_allow_html=True)

        param_ranges = {
            "Age":                (18,    100,   int),
            "Balance":            (-5000, 50000, int),
            "Call Duration":      (0,     2000,  int),
            "Campaign Contacts":  (1,     20,    int),
            "Previous Contacts":  (0,     20,    int),
        }
        pmin, pmax, ptype = param_ranges[sweep_param]
        sweep_vals = np.linspace(pmin, pmax, sweep_steps).astype(ptype)

        sim_probs = []
        for sv in sweep_vals:
            _a = int(sv) if sweep_param == "Age"               else age
            _b = int(sv) if sweep_param == "Balance"            else balance
            _d = int(sv) if sweep_param == "Call Duration"      else duration
            _c = max(1, int(sv)) if sweep_param == "Campaign Contacts" else campaign
            _p = int(sv) if sweep_param == "Previous Contacts"  else previous

            _input_df = build_input_row(
                _a, _b, _d, _c, _p,
                job, marital, education, default_credit,
                housing, loan, contact, month, poutcome
            )
            _, _pr = run_prediction(_input_df)
            sim_probs.append(round(_pr * 100, 2))

        with sim_col2:
            df_sim = pd.DataFrame({"Parameter Value": sweep_vals, "Subscription Probability (%)": sim_probs})
            st.line_chart(df_sim.set_index("Parameter Value"), height=280, use_container_width=True)

        # highlight max / min
        max_idx = int(np.argmax(sim_probs))
        min_idx = int(np.argmin(sim_probs))
        s1, s2, s3 = st.columns(3)
        s1.metric("Peak Probability",   f"{max(sim_probs):.1f}%",  f"at {sweep_param}={sweep_vals[max_idx]}")
        s2.metric("Lowest Probability", f"{min(sim_probs):.1f}%",  f"at {sweep_param}={sweep_vals[min_idx]}")
        s3.metric("Probability Range",  f"{max(sim_probs)-min(sim_probs):.1f}pp")

        # insight
        diff = max(sim_probs) - min(sim_probs)
        if diff > 30:
            insight, icol = f"⚡ {sweep_param} is a highly influential feature — sweeping it shifts probability by {diff:.0f}pp.", "#00ff88"
        elif diff > 10:
            insight, icol = f"⚠️ {sweep_param} has moderate influence — a {diff:.0f}pp swing across its range.", "#ffcc44"
        else:
            insight, icol = f"ℹ️ {sweep_param} has low influence — only {diff:.1f}pp variation across its full range.", "#7ecfff"
        st.markdown(f"""
        <div style="background:rgba(0,0,0,0.25);border-left:3px solid {icol};border-radius:0 8px 8px 0;
                    padding:0.8rem 1.2rem;margin-top:0.5rem;">
          <span style="font-size:0.78rem;color:#c8d6e8;">{insight}</span>
        </div>
        """, unsafe_allow_html=True)

# ────────────────────────────────────────────────────────────────────────────
# TAB 4  — PREDICTION HISTORY
# ────────────────────────────────────────────────────────────────────────────
with tab4:
    st.markdown('<div style="font-family:Orbitron,sans-serif;color:#00e5ff;font-size:0.65rem;letter-spacing:3px;margin-bottom:1rem;">◈ SESSION PREDICTION HISTORY</div>', unsafe_allow_html=True)

    if not st.session_state.history:
        st.markdown("""
        <div style="text-align:center;padding:3rem;background:rgba(0,180,255,0.02);
                    border:1px dashed rgba(0,180,255,0.15);border-radius:10px;">
          <div style="font-size:2.5rem;margin-bottom:1rem;">📋</div>
          <div style="color:#6ec6ff;font-size:0.78rem;letter-spacing:1px;">No predictions yet this session.<br>Run a prediction from the ⚡ PREDICT tab.</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        h_df = pd.DataFrame(st.session_state.history)
        h_df.index = range(1, len(h_df) + 1)
        h_df.index.name = "#"

        # summary metrics
        total     = len(h_df)
        sub_count = sum(1 for r in st.session_state.history if "✅" in r["Prediction"])
        nosub     = total - sub_count
        hc1, hc2, hc3, hc4 = st.columns(4)
        hc1.metric("Total Predictions", total)
        hc2.metric("Will Subscribe ✅",  sub_count)
        hc3.metric("Won't Subscribe ❌", nosub)
        hc4.metric("Conversion Rate",   f"{sub_count/total*100:.1f}%")

        st.markdown("<br>", unsafe_allow_html=True)
        st.dataframe(h_df, use_container_width=True)

        # clear button
        if st.button("🗑️  Clear History", key="clear_hist"):
            st.session_state.history = []
            st.rerun()

        # download
        csv_data = h_df.to_csv().encode("utf-8")
        st.download_button(
            label="⬇️  Download History as CSV",
            data=csv_data,
            file_name="prediction_history.csv",
            mime="text/csv",
        )

# ────────────────────────────────────────────────────────────────────────────
# TAB 5  — ABOUT
# ────────────────────────────────────────────────────────────────────────────
with tab5:
    st.markdown("""
    <div style="max-width:820px;">
      <div style="font-family:'Orbitron',sans-serif;color:#00e5ff;font-size:0.7rem;letter-spacing:3px;margin-bottom:1.4rem;">◈ SYSTEM DOCUMENTATION</div>

      <div style="background:rgba(0,180,255,0.04);border:1px solid rgba(0,180,255,0.14);border-radius:10px;padding:1.4rem;margin-bottom:1.2rem;">
        <div style="font-family:'Orbitron',sans-serif;color:#00e5ff;font-size:0.65rem;letter-spacing:2px;margin-bottom:0.7rem;">WHAT THIS SYSTEM DOES</div>
        <p style="color:#a8d4f0;line-height:1.9;font-size:0.8rem;margin:0;">
          Marketing Campaign Prediction uses a trained binary classification model to predict whether a 
          bank customer will subscribe to a term deposit product. It analyses demographic and campaign 
          interaction features and outputs a probability score alongside a class verdict. The What-If 
          Simulator lets you explore how each feature impacts the outcome interactively.
        </p>
      </div>

      <div style="background:rgba(0,180,255,0.04);border:1px solid rgba(0,180,255,0.14);border-radius:10px;padding:1.4rem;margin-bottom:1.2rem;">
        <div style="font-family:'Orbitron',sans-serif;color:#00e5ff;font-size:0.65rem;letter-spacing:2px;margin-bottom:0.9rem;">INPUT FEATURES</div>
    """, unsafe_allow_html=True)

    for fn, fd in [
        ("Age",               "Customer age in years (18–100)"),
        ("Balance",           "Average annual account balance in euros"),
        ("Call Duration",     "Duration of last contact in seconds — higher is generally better"),
        ("Campaign Contacts", "Number of contacts performed during this campaign"),
        ("Previous Contacts", "Contacts before this campaign — indicates familiarity"),
        ("Job",               "Customer occupation category"),
        ("Marital Status",    "Marital status of the customer"),
        ("Education",         "Highest education level attained"),
        ("Housing Loan",      "Whether the customer has an active housing loan"),
        ("Personal Loan",     "Whether the customer has an active personal loan"),
        ("Credit Default",    "Whether the customer has credit in default"),
        ("Contact Method",    "Communication type: cellular tends to outperform telephone"),
        ("Last Contact Month","Month of the last contact in the current campaign"),
        ("Previous Outcome",  "Outcome of the previous marketing campaign"),
    ]:
        st.markdown(f"""
        <div style="display:flex;gap:1rem;align-items:center;background:rgba(0,0,0,0.25);
                    border-radius:6px;padding:0.55rem 0.85rem;margin-bottom:0.35rem;">
          <span style="font-size:0.65rem;color:#00e5ff;letter-spacing:1px;min-width:170px;">{fn}</span>
          <span style="font-size:0.7rem;color:#6ec6ff;">{fd}</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
      </div>
      <div style="background:rgba(255,60,80,0.04);border:1px solid rgba(255,60,80,0.18);border-radius:10px;padding:1.2rem;">
        <div style="font-family:'Orbitron',sans-serif;color:#ff8899;font-size:0.65rem;letter-spacing:2px;margin-bottom:0.5rem;">⚠ DISCLAIMER</div>
        <p style="color:#ffaabb;font-size:0.72rem;line-height:1.85;margin:0;">
          This application is developed for academic and research purposes only. Predictions should not be used 
          as the sole basis for commercial decisions. Model accuracy depends on training data quality and 
          may not generalise equally across all demographics or market segments.
        </p>
      </div>
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style="margin-top:4rem;border-top:1px solid rgba(0,180,255,0.1);
            padding-top:1.2rem;display:flex;justify-content:space-between;align-items:center;">
  <div style="font-size:0.55rem;color:rgba(0,180,255,0.3);letter-spacing:2px;">
    ◈ MARKETING CAMPAIGN PREDICTION — ACADEMIC ML PROJECT
  </div>
  <div style="font-size:0.55rem;color:rgba(0,180,255,0.3);letter-spacing:2px;">
    BUILT WITH STREAMLIT + SCIKIT-LEARN 📊
  </div>
</div>
""", unsafe_allow_html=True)