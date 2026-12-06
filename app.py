"""
AquaCheck - AI Water Potability Predictor (SDG 6: Clean Water and Sanitation)
Run:  streamlit run app.py
"""
import io
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="AquaCheck - SDG 6", page_icon="💧", layout="wide")
appearance = st.sidebar.radio("Appearance", ["Light", "Dark"], horizontal=True, key="appearance")

dark = appearance == "Dark"
palette = (
    "--paper:#102427;--panel:#183034;--rail:#142b2e;--ink:#edf6f2;"
    "--muted:#b3c9c3;--rule:#3c5958;--accent:#91dfcb;--selected:#244940;"
    if dark else
    "--paper:#f4f6f1;--panel:#ffffff;--rail:#e8eee8;--ink:#183833;"
    "--muted:#4e6860;--rule:#cbd8ce;--accent:#12634f;--selected:#dcece1;"
)
st.markdown("<style>:root{" + palette + "}</style>", unsafe_allow_html=True)
st.markdown("""
<style>
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {background:var(--paper);color:var(--ink)}
[data-testid="stSidebar"] {background:var(--rail);border-right:1px solid var(--rule)}
.stApp :is(h1,h2,h3,label,p,li,small) {color:var(--ink)}
.stApp [data-testid="stCaptionContainer"] p {color:var(--muted)}
.block-container {max-width:82rem;padding-top:3.5rem}
.aqua-hero {position:relative;isolation:isolate;overflow:hidden;padding:clamp(22px,4vw,48px);
  border-radius:14px;background:#123e37;border-left:6px solid #57b99d;margin-bottom:18px}
.aqua-hero:after {content:'';position:absolute;inset:0 0 0 45%;z-index:-1;opacity:.5;
  background:repeating-radial-gradient(ellipse at 105% 140%,transparent 0 17px,#508478 18px 19px,transparent 20px 29px);
  mask-image:linear-gradient(to right,transparent,#000 50%)}
.stApp .aqua-hero h1 {color:#f6faf2;font:600 clamp(2.1rem,5vw,3.8rem)/1.08 Georgia,serif;letter-spacing:-.04em;margin:0;padding:0}
.stApp .aqua-hero p {color:#d8ece1;max-width:38rem;margin:12px 0 0;font-size:1rem}
.stTabs [data-baseweb="tab-list"] {gap:.3rem;background:var(--panel);border:1px solid var(--rule);
  border-radius:10px;padding:4px;overflow-x:auto}
.stTabs [data-baseweb="tab"] {padding:0 .9rem;border-radius:6px;color:var(--muted);height:39px;white-space:nowrap}
.stTabs [data-baseweb="tab"][aria-selected="true"] {background:var(--selected);color:var(--accent)}
.stTabs [data-baseweb="tab"] p {color:inherit;font-weight:600}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"] {display:none}
[data-testid="stMetric"] {padding:14px 18px;background:var(--panel);border:1px solid var(--rule);
  border-left:3px solid var(--accent);border-radius:8px;color:var(--ink)}
[data-testid="stMetricValue"] {color:var(--accent);font-variant-numeric:tabular-nums}
.stApp :is([data-baseweb="input"],[data-baseweb="select"] > div,[data-testid="stExpander"]) {
  background:var(--panel);color:var(--ink);border-color:var(--rule)}
.stApp :is(input,[data-baseweb="input"] > div) {background:var(--panel);color:var(--ink)}
.stApp :is([data-testid="stBaseButton-secondary"],[data-testid="stDownloadButton"] button) {
  background:var(--panel);color:var(--accent);border-color:var(--rule)}
.stApp :is([data-testid="stBaseButton-secondary"],[data-testid="stDownloadButton"] button):hover {border-color:var(--accent)}
.stApp button:focus-visible {outline:2px solid var(--accent);outline-offset:2px}
@media(max-width:700px){.block-container{padding:3.5rem 1rem 2rem}.aqua-hero{padding:22px 18px}
.stTabs [data-baseweb="tab"]{padding:0 .65rem}.aqua-hero:after{inset-inline-start:65%}}
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# 1. Parameters: safe range (lo, hi), scale s, weight w for the WQI, default d
#    Limits follow BIS IS 10500 / WHO drinking-water guidelines.
# ----------------------------------------------------------------------------
PARAMS = [
    dict(k="ph", n="pH", u="", lo=6.5, hi=8.5, s=1.5, w=.18, mn=0.0, mx=14.0, st=.1, d=7.4),
    dict(k="tds", n="TDS", u="mg/L", lo=0, hi=500, s=500, w=.18, mn=0.0, mx=5000.0, st=10.0, d=220.0),
    dict(k="hard", n="Hardness", u="mg/L", lo=0, hi=300, s=300, w=.10, mn=0.0, mx=1000.0, st=5.0, d=150.0),
    dict(k="chl", n="Chloramines", u="mg/L", lo=0, hi=4, s=4, w=.10, mn=0.0, mx=15.0, st=.1, d=2.5),
    dict(k="sul", n="Sulfate", u="mg/L", lo=0, hi=250, s=250, w=.10, mn=0.0, mx=1000.0, st=5.0, d=60.0),
    dict(k="cond", n="Conductivity", u="µS/cm", lo=0, hi=800, s=800, w=.08, mn=0.0, mx=5000.0, st=10.0, d=350.0),
    dict(k="toc", n="Organic carbon", u="mg/L", lo=0, hi=4, s=4, w=.08, mn=0.0, mx=30.0, st=.1, d=1.5),
    dict(k="tur", n="Turbidity", u="NTU", lo=0, hi=5, s=5, w=.18, mn=0.0, mx=100.0, st=.1, d=0.8),
]
KEYS = [p["k"] for p in PARAMS]

PRESETS = {
    "Tap water": [7.4, 220, 150, 2.5, 60, 350, 1.5, .8],
    "RO water": [6.8, 40, 20, 1, 10, 60, .5, .2],
    "Borewell": [7.9, 780, 420, 3, 320, 1100, 3, 2],
    "River": [8.9, 600, 280, 5.2, 180, 900, 7, 22],
    "Pond": [9.2, 1200, 350, 6, 300, 1500, 12, 45],
}

TREAT = {
    "ph_hi": "pH is too high: use RO or acid dosing.",
    "ph_lo": "pH is too low: neutralising filter or a little soda ash.",
    "tds": "Use an RO purifier or mix with low-TDS water.",
    "hard": "Use a water softener; boiling helps for temporary hardness.",
    "chl": "Use an activated-carbon filter or let water stand uncovered.",
    "sul": "Use RO or anion-exchange treatment.",
    "cond": "Many dissolved salts: use RO or de-ionisation.",
    "toc": "Use coagulation plus activated carbon, then disinfect.",
    "tur": "Let it settle, add alum, then sand or cloth filter.",
}

KAGGLE_MAP = {"ph": "ph", "Hardness": "hard", "Solids": "tds", "Chloramines": "chl",
              "Sulfate": "sul", "Conductivity": "cond", "Organic_carbon": "toc", "Turbidity": "tur"}


def dev(p, v):
    """How far a value is outside its configured range, as a fraction of the scale (0 = safe)."""
    v = np.asarray(v, dtype=float)
    return np.clip(np.maximum(0, np.maximum((p["lo"] - v) / p["s"], (v - p["hi"]) / p["s"])), 0, 3)


def features(df):
    return np.column_stack([dev(p, df[p["k"]].values) for p in PARAMS])


# ----------------------------------------------------------------------------
# 2. Data + model
# ----------------------------------------------------------------------------
def make_data(n=1000, seed=7):
    rng = np.random.default_rng(seed)
    cols = {}
    for p in PARAMS:
        lo = p["lo"] or p["hi"] * 0.1
        inside = rng.random(n) < 0.92
        good = rng.uniform(lo, p["hi"], n)
        if p["k"] == "ph":
            bad = np.where(rng.random(n) < .5, rng.uniform(4, 6.5, n), rng.uniform(8.5, 11.5, n))
        else:
            bad = p["hi"] * (1 + rng.random(n) * 1.5)
        cols[p["k"]] = np.where(inside, good, bad)
    df = pd.DataFrame(cols)
    score = sum(p["w"] * dev(p, df[p["k"]].values) for p in PARAMS)
    y = (score < .03).astype(int)
    flip = rng.random(n) < .04                       # 4% label noise
    df["potable"] = np.where(flip, 1 - y, y)
    return df


@st.cache_resource
def train_synthetic():
    df = make_data()
    X, y = features(df), df["potable"].values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=7)
    m = LogisticRegression(C=10, max_iter=2000).fit(Xtr, ytr)
    return dict(kind="synthetic", model=m, train=m.score(Xtr, ytr), test=m.score(Xte, yte),
                baseline=np.mean(yte == np.bincount(ytr).argmax()),
                cm=confusion_matrix(yte, m.predict(Xte), labels=[0, 1]), imp=np.abs(m.coef_[0]), n=len(df))


@st.cache_resource
def train_csv(raw: bytes):
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        return dict(error=f"Could not read the CSV: {exc}")
    df.columns = df.columns.str.strip()
    df = df.rename(columns=KAGGLE_MAP)
    need = KEYS + ["Potability"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        return dict(error=f"Missing columns: {miss}. Use the Kaggle 'water_potability.csv' format.")
    df = df[need].copy()
    for col in need:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Potability"])
    df = df[~np.isinf(df[KEYS]).any(axis=1)].dropna(subset=KEYS, how="all")
    df = df[df["Potability"].isin([0, 1])]
    if len(df) < 10:
        return dict(error="The CSV needs at least 10 usable rows after removing invalid values.")
    if df["Potability"].nunique() < 2:
        return dict(error="The Potability column must contain both 0 (not potable) and 1 (potable).")
    if df["Potability"].value_counts().min() < 2:
        return dict(error="Each Potability class needs at least 2 rows for a stratified train/test split.")
    try:
        Xtr, Xte, ytr, yte = train_test_split(
            df[KEYS].values, df["Potability"].astype(int).values,
            test_size=.2, random_state=7, stratify=df["Potability"]
        )
    except ValueError as exc:
        return dict(error=f"Could not create a train/test split: {exc}")
    empty = np.isnan(Xtr).all(axis=0)
    if empty.any():
        missing = ", ".join(np.asarray(KEYS)[empty])
        return dict(error=f"No training measurements available for: {missing}.")
    forest = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=7)
    m = make_pipeline(SimpleImputer(strategy="median"), forest).fit(Xtr, ytr)
    return dict(kind="csv", model=m, train=m.score(Xtr, ytr), test=m.score(Xte, yte),
                baseline=np.mean(yte == np.bincount(ytr).argmax()),
                cm=confusion_matrix(yte, m.predict(Xte), labels=[0, 1]), imp=forest.feature_importances_, n=len(df))


def predict(bundle, values):
    row = pd.DataFrame([values], columns=KEYS)
    X = features(row) if bundle["kind"] == "synthetic" else row.values
    return float(bundle["model"].predict_proba(X)[0, 1])


# ----------------------------------------------------------------------------
# 3. Helpers
# ----------------------------------------------------------------------------
def limit_text(p):
    return "6.5 to 8.5" if p["k"] == "ph" else f"up to {p['hi']}"


def mark_custom():
    st.session_state["preset"] = "Custom"


def apply_preset():
    name = st.session_state["preset"]
    if name in PRESETS:
        for p, v in zip(PARAMS, PRESETS[name]):
            st.session_state[p["k"]] = float(v)


# session defaults
for p in PARAMS:
    st.session_state.setdefault(p["k"], float(p["d"]))
st.session_state.setdefault("log", [])

# ----------------------------------------------------------------------------
# 4. Sidebar: model choice
# ----------------------------------------------------------------------------
with st.sidebar:
    st.title("💧 AquaCheck")
    st.caption("AI water potability predictor\nSDG 6: Clean Water & Sanitation")
    mode = st.radio("Training data", ["Generated examples", "Upload Kaggle CSV"])
    bundle = train_synthetic()
    if mode.startswith("Upload"):
        up = st.file_uploader("water_potability.csv", type="csv")
        if up is not None:
            b = train_csv(up.getvalue())
            if "error" in b:
                st.error(b["error"])
            else:
                bundle = b
                st.success("Model trained on your CSV (Random Forest).")
        else:
            st.info("No file yet. Using the synthetic model.")
    st.metric("Test accuracy", f"{bundle['test'] * 100:.1f}%")
    st.caption("Educational tool only. Confirm drinking water with a certified lab.")

st.markdown("""
<section class="aqua-hero">
  <h1>Water quality screening</h1>
  <p>Inspect a sample’s measurements, compare ranges, and download its report.</p>
</section>
""", unsafe_allow_html=True)
water_check, resources, about = st.tabs(["Water Check", "Water Resources", "About AI"])
with resources:
    saver, purifier, rain, hygiene = st.tabs(["Save Water", "Purifier Guide", "Rain Harvest", "Hygiene"])

# ----------------------------------------------------------------------------
# 5. Predict
# ----------------------------------------------------------------------------
with water_check:
    st.selectbox("Sample", list(PRESETS) + ["Custom"], key="preset", on_change=apply_preset)
    with st.expander("Edit measurements", expanded=st.session_state["preset"] == "Custom"):
        cols = st.columns(4)
        for i, p in enumerate(PARAMS):
            with cols[i % 4]:
                st.number_input(f"{p['n']} {('(' + p['u'] + ')') if p['u'] else ''}", min_value=p["mn"], max_value=p["mx"],
                                step=float(p["st"]), key=p["k"], on_change=mark_custom, help=f"Configured range: {limit_text(p)}")
    vals = [float(st.session_state[k]) for k in KEYS]
    x = [float(dev(p, v)) for p, v in zip(PARAMS, vals)]
    prob = predict(bundle, vals)
    wqi = round(max(0, 100 - 100 * sum(p["w"] * min(2 * xi, 1) for p, xi in zip(PARAMS, x))))
    cat = "Excellent" if wqi >= 80 else "Good" if wqi >= 60 else "Poor" if wqi >= 40 else "Very poor"

    st.divider()
    preset = st.session_state["preset"]
    sample = "Custom readings" if preset == "Custom" else f"{preset} · Demo preset"
    model_source = ("Random Forest · Uploaded CSV" if bundle["kind"] == "csv"
                    else "Logistic Regression · Generated examples")
    st.subheader(sample)
    st.caption(f"Model source · {model_source}")
    table = pd.DataFrame({
        "Measurement": [p["n"] for p in PARAMS],
        "Value": vals,
        "Unit": [p["u"] or "unitless" for p in PARAMS],
        "Configured range": [limit_text(p) for p in PARAMS],
        "Status": ["Within range" if xi == 0 else "Outside range" for xi in x],
    })
    st.write(f"**{sum(xi > 0 for xi in x)} of {len(x)} readings outside the configured ranges**")
    st.dataframe(table, hide_index=True, use_container_width=True)

    verdict = "High" if prob >= .7 else "Intermediate" if prob >= .4 else "Low"
    m1, m2 = st.columns(2)
    m1.metric("Model score for the potable class", f"{prob:.0%}")
    m2.metric("AquaCheck index", f"{wqi}/100")
    st.caption("The model score estimates the dataset label. The AquaCheck index summarizes "
               "weighted deviations from the configured ranges. Confirm drinking-water quality with a certified lab.")

    report = (f"AquaCheck screening report\nSample: {sample}\nModel: {model_source}\n"
              + table.to_string(index=False)
              + f"\nModel score for the potable class: {prob:.0%} ({verdict})\nAquaCheck index: {wqi}/100"
              + "\nEducational screening only. Confirm drinking-water quality with a certified lab.")

    b1, b2, _ = st.columns([1, 1, 3])
    if b1.button("＋ Save to log"):
        st.session_state["log"].append({"Time": datetime.now().strftime("%H:%M:%S"), "Sample": sample, "Model": model_source,
                                        "Potable class score (%)": round(prob * 100), "AquaCheck index": wqi,
                                        **{p["n"]: v for p, v in zip(PARAMS, vals)}})
    b2.download_button("📋 Download report", report, file_name="aquacheck_report.txt")

    if st.session_state["log"]:
        st.subheader("Test log")
        log = pd.DataFrame(st.session_state["log"])
        st.dataframe(log, hide_index=True)
        st.download_button("Download log (CSV)", log.to_csv(index=False), file_name="aquacheck_log.csv")

# ----------------------------------------------------------------------------
# 6. Water saver (SDG 6.4)
# ----------------------------------------------------------------------------
with saver:
    st.subheader("Daily water-use calculator")
    c = st.columns(3)
    n = int(c[0].number_input("People in home", 1, 50, 4))
    shw = c[1].number_input("Shower minutes (per person)", 0.0, 60.0, 8.0)
    fl = c[2].number_input("Toilet flushes (per person)", 0.0, 30.0, 5.0)
    c = st.columns(3)
    br = c[0].number_input("Tap running while brushing (min, per person)", 0.0, 20.0, 3.0)
    ld = c[1].number_input("Laundry loads per week (home)", 0.0, 30.0, 4.0)
    dw = c[2].number_input("Tap open for dishes (min per day, home)", 0.0, 120.0, 15.0)
    items = {"Bathing": shw * 9, "Toilet": fl * 6, "Brushing": br * 6,
             "Laundry": ld * 60 / 7 / n, "Dishes": dw * 6 / n, "Drinking and cooking": 8}
    total = sum(items.values())
    st.metric("Water use per person per day", f"{total:.0f} L",
              "above 135 L benchmark" if total > 135 else "within 135 L benchmark", delta_color="inverse")
    st.bar_chart(pd.Series(items))
    saving = max(0, shw * 9 - 15) + max(0, br * 6 - 1)
    st.markdown(f"""
- Bucket bath (about 15 L) and a mug while brushing can save **{saving:.0f} L** per person per day, **{saving * n * 365 / 1000:.0f} kilolitres** a year for your home.
- Fix leaking taps: one drip per second wastes around 10,000 L a year.
- Reuse RO reject water for mopping and plants.
- Run washing machines with a full load.
""")

# ----------------------------------------------------------------------------
# 7. Purifier advisor
# ----------------------------------------------------------------------------
with purifier:
    st.subheader("Purifier advisor")
    st.caption("Uses the values from Water Check.")
    src = st.selectbox("Water source", ["Municipal / tap", "Borewell / handpump", "Tanker / storage tank",
                                        "River / pond / open well"])
    g = dict(zip(KEYS, vals))
    germ = not src.startswith("Municipal") or g["tur"] > 1 or g["toc"] > 4
    ro = g["tds"] > 500 or g["hard"] > 300 or g["sul"] > 250 or g["cond"] > 800
    rows = []
    if g["tur"] > 1:
        rows.append(("Sediment / cloth pre-filter", f"Turbidity is {g['tur']} NTU, remove particles first.", "every 3 to 6 months"))
    if g["chl"] > 4 or g["toc"] > 4:
        rows.append(("Activated carbon filter", "Chloramines or organic carbon are high.", "every 6 months"))
    if ro:
        rows.append(("RO purifier", "TDS, hardness, sulfate or conductivity is above the limit. Reuse reject water.", "membrane every 2 to 3 years"))
    if germ:
        rows.append(("UV or UF stage", "Source or turbidity suggests germs. RO alone does not guarantee disinfection.", "UV lamp every 12 months"))
    if g["ph"] < 6.5 or g["ph"] > 8.5:
        rows.append(("pH-balancing cartridge", f"pH is {g['ph']}, outside 6.5 to 8.5.", "about 6 to 12 months"))
    if not rows:
        rows.append(("Basic UF or carbon candle", "Values are within limits, light filtering is enough.", "every 6 months"))
    rows.append(("Storage tank hygiene", "Keep tanks covered and clean.", "scrub every 6 months"))
    st.dataframe(pd.DataFrame(rows, columns=["Stage", "Why", "Maintenance"]), hide_index=True)
    st.caption("Tip: if TDS is under 500 mg/L you often do not need RO. It wastes water.")
    with st.expander("Emergency disinfection (no purifier)"):
        st.markdown("""
- **Boil:** rolling boil for 1 minute, cool and keep covered.
- **Chlorine:** about 2 drops of plain 5% bleach per litre (or a chlorine tablet as per label), mix, wait 30 minutes.
- **Sunlight (SODIS):** clear PET bottle of clear water, 6 hours in full sun.
- Cloudy water? Strain through clean cloth first.
""")

# ----------------------------------------------------------------------------
# 8. Rainwater harvesting
# ----------------------------------------------------------------------------
with rain:
    st.subheader("Rainwater harvesting calculator")
    st.caption("Use your city's annual rainfall.")
    c = st.columns(4)
    area = c[0].number_input("Roof area (m²)", 0.0, 100000.0, 100.0)
    rain = c[1].number_input("Annual rainfall (mm)", 0.0, 6000.0, 800.0)
    roof = c[2].selectbox("Roof type", {"Concrete": .85, "Clay tiles": .75, "Metal sheet": .9}.keys())
    ppl = int(c[3].number_input("People", 1, 100, 4, key="rw_ppl"))
    coef = {"Concrete": .85, "Clay tiles": .75, "Metal sheet": .9}[roof]
    litres = area * rain * coef * .9               # 10% first-flush loss
    need = 45 * ppl                                # non-potable use per day
    k1, k2, k3 = st.columns(3)
    k1.metric("Usable harvest", f"{litres:,.0f} L/year")
    k2.metric("Days of non-potable supply", f"{litres / need:.0f}")
    k3.metric("Tank for 15-day dry spell", f"{need * 15:,.0f} L")
    st.markdown("""
- Fit a mesh and a first-flush diverter on the downpipe.
- Send extra water to a recharge pit or borewell to lift groundwater.
- Keep the tank covered. Treat the water before drinking.
""")

# ----------------------------------------------------------------------------
# 9. Sanitation check (SDG 6.2)
# ----------------------------------------------------------------------------
with hygiene:
    st.subheader("Home sanitation and hygiene check")
    HC = [("Safe toilet (sewer or septic) at home", "Use a safe toilet. Open defecation pollutes water sources."),
          ("Hands washed with soap after toilet and before meals", "Wash hands with soap. It greatly reduces diarrhoea."),
          ("Water tank cleaned in the last 6 months", "Scrub and rinse the tank every 6 months."),
          ("Drinking water stored in a covered container", "Use a covered container with a tap. Do not dip hands or cups."),
          ("Drinking water is filtered, boiled or UV treated", "Treat drinking water before use."),
          ("No stagnant water around the house", "Empty coolers, pots and tyres weekly to stop mosquitoes."),
          ("Taps and pipes have no leaks", "Fix leaks. Dirty water can enter leaking pipes."),
          ("Wet and dry waste kept separate", "Separate waste and compost wet waste. Keep garbage away from water."),
          ("Septic tank or soak pit is about 10 m or more from the borewell", "Keep septic tanks away from drinking-water sources."),
          ("Sanitary waste is wrapped and binned, never flushed", "Wrap sanitary waste and bin it. Never flush it.")]
    ticks = [st.checkbox(h[0], key=f"hc{i}") for i, h in enumerate(HC)]
    score = round(sum(ticks) / len(HC) * 100)
    st.metric("Hygiene score", f"{score}%", "Excellent" if score >= 80 else "Getting there" if score >= 50 else "Needs attention")
    st.progress(score / 100)
    missing = [h[1] for h, t in zip(HC, ticks) if not t]
    if missing:
        st.markdown("**Fix these first**\n" + "\n".join(f"- {m}" for m in missing))
    else:
        st.success("Great hygiene! Share these habits with neighbours.")
    st.caption("Loose motions or vomiting? Give ORS and see a doctor if it is severe or lasts more than a day.")

# ----------------------------------------------------------------------------
# 10. About the AI
# ----------------------------------------------------------------------------
with about:
    st.subheader("How the AI works")
    if bundle["kind"] == "synthetic":
        st.markdown(f"""
1. **Data:** {bundle['n']} synthetic water samples made from the configured measurement ranges, with 4% label noise.
2. **Features:** for each of 8 parameters, how far the value is outside its configured range.
3. **Model:** Logistic Regression (scikit-learn), 80% train / 20% test.
4. **Output:** potable-class model score and the AquaCheck index.
""")
    else:
        st.markdown(f"Model: **Random Forest** trained on your CSV ({bundle['n']} rows), 80% train / 20% test.")
    a, b = st.columns(2)
    a.metric("Training accuracy", f"{bundle['train'] * 100:.1f}%")
    b.metric("Test accuracy", f"{bundle['test'] * 100:.1f}%")
    cm = bundle["cm"]
    st.write(f"Holdout: **{cm.sum()} samples** · Training-majority baseline on holdout: "
             f"**{bundle['baseline']:.1%}** · Labeled non-potable, predicted potable: "
             f"**{cm[0, 1]} of {cm[0].sum()}**")
    st.write("**Confusion matrix (test set)**")
    st.dataframe(pd.DataFrame(bundle["cm"], index=["Actual: not potable", "Actual: potable"],
                              columns=["Pred: not potable", "Pred: potable"]))
    st.write("**Feature importance**")
    st.bar_chart(pd.Series(bundle["imp"], index=[p["n"] for p in PARAMS]))
    st.markdown("""
**SDG 6 targets:** 6.1 safe drinking water, 6.2 sanitation and hygiene, 6.3 water quality, 6.4 water-use efficiency.

Scores describe the active dataset. Generated examples follow the app’s labeling rules.
""")
