"""
Car Rental Availability & Fleet Planning Dashboard
Rental Duration Prediction (Random Forest) + Vehicle Utilization Profiling (K-Means)
Run:  streamlit run app.py
"""
import io
import math
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
st.set_page_config(page_title="Car Rental Fleet Planning Dashboard", layout="wide")

REQUIRED = ["booking_id", "vehicle_id", "vehicle_type", "vehicle_age_band", "seats", "transmission",
            "customer_type", "rental_purpose", "with_driver", "booking_date", "pickup_date",
            "booked_days", "daily_rate", "actual_return_date", "rental_duration_days",
            "total_amount", "booking_status"]
TARGET = "rental_duration_days"
CAT = ["vehicle_type", "vehicle_age_band", "transmission", "customer_type",
       "rental_purpose", "with_driver", "pickup_dow"]
NUM = ["seats", "booked_days", "lead_days", "pickup_month"]
FEATS = ["utilization", "n_bookings", "avg_duration", "revenue_per_avail_day",
         "idle_days", "maint_days", "weekend_share"]


# ============================ DEMO DATA (SYNTHETIC) ============================
@st.cache_data
def make_demo_data():
    """SYNTHETIC data for testing only. Not real business data."""
    rng = np.random.default_rng(11)
    START, END = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-11-30")
    FLEET = [
        ("V01", "Business A", "Sedan", "0-5 yrs", 5, "Automatic", "high", 1500),
        ("V02", "Business A", "Sedan", "6-10 yrs", 5, "Manual", "mid", 1300),
        ("V03", "Business A", "Sedan", "0-5 yrs", 5, "Automatic", "mid", 1500),
        ("V04", "Business A", "SUV", "0-5 yrs", 7, "Automatic", "high", 2800),
        ("V05", "Business A", "SUV", "6-10 yrs", 7, "Automatic", "mid", 2400),
        ("V06", "Business A", "Van", "6-10 yrs", 12, "Manual", "high", 3200),
        ("V07", "Business A", "Van", "11+ yrs", 12, "Manual", "low", 2800),
        ("V08", "Business A", "Pickup", "6-10 yrs", 5, "Manual", "mid", 2600),
        ("V09", "Business A", "Pickup", "11+ yrs", 5, "Manual", "low", 2200),
        ("V10", "Business A", "Motorcycle", "0-5 yrs", 2, "Manual", "mid", 500),
        ("V11", "Business B", "Sedan", "6-10 yrs", 5, "Automatic", "mid", 1400),
        ("V12", "Business B", "Sedan", "11+ yrs", 5, "Manual", "low", 1100),
        ("V13", "Business B", "SUV", "0-5 yrs", 7, "Automatic", "high", 2900),
        ("V14", "Business B", "SUV", "11+ yrs", 7, "Manual", "low", 2000),
        ("V15", "Business B", "Van", "0-5 yrs", 12, "Automatic", "mid", 3300),
        ("V16", "Business B", "Pickup", "0-5 yrs", 5, "Manual", "high", 2900),
        ("V17", "Business B", "Pickup", "6-10 yrs", 5, "Manual", "low", 2300),
        ("V18", "Business B", "Motorcycle", "6-10 yrs", 2, "Manual", "low", 450),
    ]
    GAP = {"high": 0.5, "mid": 2.0, "low": 6.0}
    CUST = ["Individual", "Tourist", "Business", "Government", "Event"]
    CUST_P = {"default": [0.45, 0.20, 0.15, 0.10, 0.10], "Van": [0.10, 0.30, 0.20, 0.15, 0.25],
              "Motorcycle": [0.90, 0.10, 0.0, 0.0, 0.0]}
    PURPOSE = {"Individual": (["Travel", "Errand", "Event"], [0.4, 0.4, 0.2]),
               "Tourist": (["Travel"], [1.0]), "Business": (["Business"], [1.0]),
               "Government": (["Business", "Event"], [0.8, 0.2]), "Event": (["Event"], [1.0])}
    DAYS = {"Travel": ([2, 3, 4, 5, 7], [0.25, 0.30, 0.20, 0.15, 0.10]),
            "Errand": ([1, 2], [0.7, 0.3]), "Event": ([1, 2], [0.7, 0.3]),
            "Business": ([1, 2, 3, 4, 5], [0.30, 0.30, 0.20, 0.10, 0.10])}
    OVER = {"Individual": 0.15, "Tourist": 0.30, "Business": 0.15, "Government": 0.35, "Event": 0.10}
    EARLY = {"Individual": 0.20, "Tourist": 0.10, "Business": 0.15, "Government": 0.05, "Event": 0.10}
    rows, maint = [], []
    for vid, biz, vtype, age, seats, trans, demand, rate in FLEET:
        t = START + pd.Timedelta(days=int(rng.integers(0, 5)))
        while True:
            t += pd.Timedelta(days=int(rng.poisson(GAP[demand])))
            if t > END:
                break
            cust = rng.choice(CUST, p=CUST_P.get(vtype, CUST_P["default"]))
            purposes, pp = PURPOSE[cust]
            purpose = rng.choice(purposes, p=pp)
            d_opts, d_p = DAYS[purpose]
            booked = int(rng.choice(d_opts, p=d_p))
            p_drv = 0.0 if vtype == "Motorcycle" else max(
                0.15, 0.6 if vtype == "Van" else 0.15, 0.7 if cust == "Event" else 0.15,
                0.6 if cust == "Government" else 0.15)
            drv = "Yes" if rng.random() < p_drv else "No"
            lead = max(0, int(rng.geometric(0.25)) - 1)
            base = {"vehicle_id": vid, "business": biz, "vehicle_type": vtype, "vehicle_age_band": age,
                    "seats": seats, "transmission": trans, "customer_type": cust,
                    "rental_purpose": purpose, "with_driver": drv,
                    "booking_date": (t - pd.Timedelta(days=lead)).date().isoformat(),
                    "pickup_date": t.date().isoformat(), "booked_days": booked, "daily_rate": rate}
            if rng.random() < 0.05:
                rows.append({**base, "actual_return_date": None, "rental_duration_days": np.nan,
                             "total_amount": np.nan, "booking_status": "Cancelled"})
                continue
            over = OVER[cust] + (0.10 if t.month in {4, 5, 12} else 0.0)
            r = rng.random()
            delta = (2 if rng.random() < 0.25 else 1) if r < over else (-1 if r < over + EARLY[cust] else 0)
            actual = max(1, booked + delta)
            ret = t + pd.Timedelta(days=actual)
            if ret > END:
                break
            rows.append({**base, "actual_return_date": ret.date().isoformat(),
                         "rental_duration_days": actual,
                         "total_amount": (rate + (800 if drv == "Yes" else 0)) * actual,
                         "booking_status": "Completed"})
            t = ret + pd.Timedelta(days=1)
            if rng.random() < 0.04:
                m = int(rng.integers(1, 5))
                maint.append({"vehicle_id": vid, "start_date": t.date().isoformat(), "maintenance_days": m})
                t += pd.Timedelta(days=m)
    bk = pd.DataFrame(rows).sort_values(["pickup_date", "vehicle_id"]).reset_index(drop=True)
    bk.insert(0, "booking_id", [f"B-{i + 1:04d}" for i in range(len(bk))])
    return bk, pd.DataFrame(maint)


# ============================ DATA LOADING ============================
def prepare(raw):
    d = raw.copy()
    for c in ["booking_date", "pickup_date", "actual_return_date"]:
        d[c] = pd.to_datetime(d[c], errors="coerce")
    d["lead_days"] = (d["pickup_date"] - d["booking_date"]).dt.days.clip(lower=0)
    d["pickup_dow"] = d["pickup_date"].dt.day_name().str[:3]
    d["pickup_month"] = d["pickup_date"].dt.month
    d["is_weekend"] = (d["pickup_date"].dt.dayofweek >= 5).astype(int)
    if "business" not in d.columns:
        d["business"] = "Business"
    return d


def completed_only(d):
    c = d[d["booking_status"] == "Completed"].dropna(subset=[TARGET, "pickup_date", "booked_days"]).copy()
    c["lead_days"] = c["lead_days"].fillna(0)
    return c


# ============================ MODELS ============================
class CategoryMean(BaseEstimator, RegressorMixin):
    def fit(self, X, y):
        self.means_ = pd.Series(np.asarray(y, float), index=X.index).groupby(X["customer_type"]).mean()
        self.global_ = float(np.mean(y))
        return self

    def predict(self, X):
        return X["customer_type"].map(self.means_).fillna(self.global_).to_numpy()


class BookedDays(BaseEstimator, RegressorMixin):
    def fit(self, X, y):
        return self

    def predict(self, X):
        return X["booked_days"].to_numpy(dtype=float)


def prep():
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
                              ("num", "passthrough", NUM)])


def new_rf(**kw):
    params = dict(n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=-1)
    params.update(kw)
    return Pipeline([("prep", prep()), ("model", RandomForestRegressor(**params))])


@st.cache_resource(show_spinner="Training models...")
def train_models(c, tune):
    X, y = c[CAT + NUM], c[TARGET]
    best_params, tuned_cv = None, None
    if tune:
        grid = {"model__n_estimators": [100, 300], "model__max_depth": [None, 6, 12],
                "model__min_samples_leaf": [1, 2, 5]}
        gs = GridSearchCV(new_rf(), grid, cv=KFold(5, shuffle=True, random_state=SEED),
                          scoring="neg_mean_absolute_error", n_jobs=-1).fit(X, y)
        best_params = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
        tuned_cv = -gs.best_score_
    rf_kw = best_params or {}
    models = {"Random Forest": new_rf(**rf_kw),
              "Linear Regression": Pipeline([("prep", prep()), ("model", LinearRegression())]),
              "Average per customer type (baseline)": CategoryMean(),
              "Booked days as prediction (baseline)": BookedDays()}
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
    cv = KFold(5, shuffle=True, random_state=SEED)
    rows, preds = [], {}
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        p = m.predict(X_te)
        preds[name] = p
        rows.append({"Model": name, "MAE (test)": mean_absolute_error(y_te, p),
                     "RMSE (test)": float(np.sqrt(mean_squared_error(y_te, p))),
                     "R2 (test)": r2_score(y_te, p),
                     "MAE (5-fold CV)": -cross_val_score(models[name], X, y, cv=cv,
                                                         scoring="neg_mean_absolute_error").mean()})
    metrics = pd.DataFrame(rows).round(3)
    perm = permutation_importance(models["Random Forest"], X_te, y_te, n_repeats=10, random_state=SEED,
                                  scoring="neg_mean_absolute_error")
    imp = pd.Series(perm.importances_mean, index=X_te.columns).sort_values(ascending=False)
    final = new_rf(**rf_kw).fit(X, y)
    return {"metrics": metrics, "y_te": y_te.to_numpy(), "pred_rf": preds["Random Forest"],
            "importance": imp, "final": final, "best_params": best_params, "tuned_cv": tuned_cv}


def predict_range(final, pickup_date, booking):
    pickup = pd.Timestamp(pickup_date)
    row = {**booking, "pickup_dow": pickup.day_name()[:3], "pickup_month": pickup.month}
    Xt = final.named_steps["prep"].transform(pd.DataFrame([row])[CAT + NUM])
    trees = np.array([t.predict(Xt)[0] for t in final.named_steps["model"].estimators_])
    mean, p10, p90 = float(trees.mean()), float(np.percentile(trees, 10)), float(np.percentile(trees, 90))
    return {"mean": mean, "p10": p10, "p90": p90,
            "expected_return": pickup + pd.Timedelta(days=int(round(mean))),
            "earliest": pickup + pd.Timedelta(days=int(math.floor(p10))),
            "latest": pickup + pd.Timedelta(days=int(math.ceil(p90)))}


# ============================ UTILIZATION + CLUSTERS ============================
def build_vehicle_month(c, maint):
    c = c.copy()
    c["month"] = c["pickup_date"].dt.to_period("M")
    months = pd.period_range(c["month"].min(), c["month"].max(), freq="M")
    grid = pd.MultiIndex.from_product([sorted(c["vehicle_id"].unique()), months],
                                      names=["vehicle_id", "month"]).to_frame(index=False)
    agg = c.groupby(["vehicle_id", "month"]).agg(
        n_bookings=("booking_id", "count"), rented_days=(TARGET, "sum"),
        avg_duration=(TARGET, "mean"), revenue=("total_amount", "sum"),
        weekend_share=("is_weekend", "mean")).reset_index()
    vm = grid.merge(agg, on=["vehicle_id", "month"], how="left").fillna(0)
    vm["maint_days"] = 0.0
    if maint is not None and len(maint):
        mt = maint.copy()
        mt["start_date"] = pd.to_datetime(mt["start_date"], errors="coerce")
        mt["month"] = mt["start_date"].dt.to_period("M")
        mm = mt.groupby(["vehicle_id", "month"])["maintenance_days"].sum().rename("md").reset_index()
        vm = vm.merge(mm, on=["vehicle_id", "month"], how="left")
        vm["maint_days"] = vm.pop("md").fillna(0)
    vm["days_in_month"] = vm["month"].dt.days_in_month
    vm["available_days"] = (vm["days_in_month"] - vm["maint_days"]).clip(lower=1)
    vm["utilization"] = (vm["rented_days"] / vm["available_days"]).clip(upper=1)
    vm["idle_days"] = (vm["available_days"] - vm["rented_days"]).clip(lower=0)
    vm["revenue_per_avail_day"] = vm["revenue"] / vm["available_days"]
    return vm


@st.cache_data(show_spinner="Clustering...")
def run_clustering(vm):
    Z = StandardScaler().fit_transform(vm[FEATS])
    ks = range(2, min(7, len(vm)))
    scores = pd.DataFrame([{"k": k,
                            "inertia": KMeans(k, n_init=10, random_state=SEED).fit(Z).inertia_,
                            "silhouette": silhouette_score(Z, KMeans(k, n_init=10, random_state=SEED).fit_predict(Z))}
                           for k in ks]).round(3)
    return Z, scores


def label_clusters(vm, Z, k):
    vm = vm.copy()
    vm["cluster"] = KMeans(k, n_init=10, random_state=SEED).fit_predict(Z)
    order = vm.groupby("cluster")["utilization"].mean().sort_values(ascending=False).index.tolist()
    if k == 2:
        names = ["High utilization", "Low utilization"]
    elif k == 3:
        names = ["High utilization", "Medium utilization", "Low utilization"]
    else:
        names = [f"Tier {i + 1} (1 = highest utilization)" for i in range(k)]
    label = {c: names[i] for i, c in enumerate(order)}
    for c in order:
        if vm.loc[vm["cluster"] == c, "maint_days"].mean() > 1.5:
            label[c] += " (maintenance months)"
    vm["cluster_name"] = vm["cluster"].map(label)
    return vm


def advice(cluster, k):
    if cluster.startswith(("High", "Tier 1")):
        return "High demand: keep available, avoid long servicing in peak months, consider adding similar vehicles."
    if cluster.startswith(("Low", f"Tier {k}")):
        return "Underused: consider promotions or discounts, or review whether to keep this vehicle."
    return "Moderate use: monitor and schedule maintenance in low-demand weeks."


# ============================ REPORT HELPERS ============================
def make_pdf(title, tables):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import landscape, A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4), leftMargin=24, rightMargin=24, topMargin=24, bottomMargin=24)
    ss = getSampleStyleSheet()
    story = [Paragraph(title, ss["Title"])]
    for name, df in tables:
        story += [Spacer(1, 10), Paragraph(name, ss["Heading2"])]
        data = [list(df.columns)] + df.astype(str).values.tolist()
        t = Table(data, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
                               ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTSIZE", (0, 0), (-1, -1), 7),
                               ("GRID", (0, 0), (-1, -1), 0.25, colors.grey)]))
        story.append(t)
    doc.build(story)
    return buf.getvalue()


# ============================ SIDEBAR: DATA ============================
st.title("Car Rental Availability & Fleet Planning Dashboard")
st.caption("Random Forest rental-duration prediction + K-Means vehicle utilization profiling")

with st.sidebar:
    st.header("Data")
    up_b = st.file_uploader("Bookings CSV", type="csv")
    up_m = st.file_uploader("Maintenance CSV (optional)", type="csv")
    tune = st.checkbox("Tune Random Forest (slower)", value=False)

using_demo = up_b is None
if using_demo:
    raw, maint = make_demo_data()
    st.warning("DEMO MODE: this is made-up (synthetic) data for testing only. It is not real business data. "
               "Upload your own bookings CSV in the sidebar. Do not report demo results as findings.")
else:
    raw = pd.read_csv(up_b)
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        st.error(f"Your bookings CSV is missing required columns: {', '.join(missing)}")
        st.stop()
    maint = pd.read_csv(up_m) if up_m is not None else pd.DataFrame(
        columns=["vehicle_id", "start_date", "maintenance_days"])

data = prepare(raw)
comp = completed_only(data)
if len(comp) < 30:
    st.error(f"Only {len(comp)} completed bookings with a valid duration. At least 30 are needed to run the models "
             "(the proposal targets 300 or more).")
    st.stop()

# ---------- Filters ----------
with st.sidebar:
    st.header("Filters")
    f_biz = st.multiselect("Business", sorted(comp["business"].unique()))
    dmin, dmax = comp["pickup_date"].min().date(), comp["pickup_date"].max().date()
    f_dates = st.date_input("Pickup date range", (dmin, dmax), min_value=dmin, max_value=dmax)
    f_type = st.multiselect("Vehicle type", sorted(comp["vehicle_type"].unique()))
    f_veh = st.multiselect("Vehicle", sorted(comp["vehicle_id"].unique()))
    f_cust = st.multiselect("Customer type", sorted(comp["customer_type"].unique()))


def apply_filters(d):
    m = pd.Series(True, index=d.index)
    if f_biz:
        m &= d["business"].isin(f_biz)
    if f_type:
        m &= d["vehicle_type"].isin(f_type)
    if f_veh:
        m &= d["vehicle_id"].isin(f_veh)
    if f_cust:
        m &= d["customer_type"].isin(f_cust)
    if isinstance(f_dates, (tuple, list)) and len(f_dates) == 2:
        m &= d["pickup_date"].between(pd.Timestamp(f_dates[0]), pd.Timestamp(f_dates[1]))
    return d[m]


fdata, fcomp = apply_filters(data), apply_filters(comp)
if fcomp.empty:
    st.warning("No completed bookings match the current filters.")
    st.stop()

# ---------- Models ----------
res = train_models(comp, tune)
vm_all = build_vehicle_month(comp, maint)
Z, k_scores = run_clustering(vm_all)
best_k = int(k_scores.loc[k_scores["silhouette"].idxmax(), "k"])
with st.sidebar:
    k_choice = st.slider("Number of clusters (k)", int(k_scores["k"].min()), int(k_scores["k"].max()), best_k,
                         help=f"Best silhouette score is at k = {best_k}.")
vm_all = label_clusters(vm_all, Z, k_choice)
vm = vm_all[vm_all["vehicle_id"].isin(fcomp["vehicle_id"].unique())]

veh_info = comp.drop_duplicates("vehicle_id").set_index("vehicle_id")[
    ["business", "vehicle_type", "vehicle_age_band", "transmission", "seats"]]
summary = vm_all.groupby("vehicle_id").agg(avg_utilization=("utilization", "mean"), bookings=("n_bookings", "sum"),
                                           revenue=("revenue", "sum"), maintenance_days=("maint_days", "sum")).round(2)
summary["main_cluster"] = vm_all.groupby("vehicle_id")["cluster_name"].agg(lambda s: s.mode().iat[0])
summary = veh_info[["business", "vehicle_type", "vehicle_age_band"]].join(summary).reset_index() \
    .sort_values("avg_utilization", ascending=False)
summary["recommendation"] = summary["main_cluster"].apply(lambda c: advice(c, k_choice))
fsummary = summary[summary["vehicle_id"].isin(fcomp["vehicle_id"].unique())]

# ---------- KPI row ----------
rf_mae = float(res["metrics"].loc[res["metrics"]["Model"] == "Random Forest", "MAE (test)"].iloc[0])
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total bookings", f"{len(fdata):,}", f"{len(fcomp):,} completed")
k2.metric("Avg duration (days)", f"{fcomp[TARGET].mean():.2f}")
k3.metric("Fleet utilization", f"{vm['utilization'].mean():.0%}")
k4.metric("Model MAE (days)", f"{rf_mae:.2f}")

tabs = st.tabs(["1 Exploration", "2 Mining", "3 Visualization", "4 Insights", "5 Decision Support", "6 Reports"])

# ============================ TAB 1: EXPLORATION ============================
with tabs[0]:
    st.subheader("Dataset overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Completed bookings", f"{len(fcomp):,}")
    c2.metric("Vehicles", fcomp["vehicle_id"].nunique())
    c3.metric("Cancelled", f"{(fdata['booking_status'] == 'Cancelled').sum():,}")
    c4.metric("Date range", f"{fcomp['pickup_date'].min():%b %d} to {fcomp['pickup_date'].max():%b %d, %Y}")
    if len(comp) < 300 or comp["vehicle_id"].nunique() < 15:
        st.info("The proposal targets at least 300 completed bookings from at least 15 vehicles. "
                f"The loaded data has {len(comp)} bookings and {comp['vehicle_id'].nunique()} vehicles.")
    st.dataframe(fcomp[["booked_days", "lead_days", TARGET, "total_amount"]].describe().round(2))
    a, b_ = st.columns(2)
    with a:
        mm = fcomp.assign(month=fcomp["pickup_date"].dt.to_period("M").astype(str)).groupby("month").size().reset_index(name="bookings")
        st.plotly_chart(px.line(mm, x="month", y="bookings", markers=True, title="Bookings per month"), width="stretch")
    with b_:
        st.plotly_chart(px.histogram(fcomp, x=TARGET, nbins=12, title="Rental duration distribution (days)"), width="stretch")
    st.subheader("Missing-value and data quality check")
    mv = data[REQUIRED].isna().sum().rename("missing").to_frame()
    mv["percent"] = (mv["missing"] / len(data) * 100).round(1)
    st.dataframe(mv[mv["missing"] > 0] if (mv["missing"] > 0).any() else pd.DataFrame({"result": ["No missing values"]}))
    st.caption("Missing return dates and durations in cancelled bookings are expected. Duplicates found: "
               f"{int(data.duplicated('booking_id').sum())}. Durations over 14 days: {int((comp[TARGET] > 14).sum())} (check with owners).")

# ============================ TAB 2: MINING ============================
with tabs[1]:
    st.subheader("Regression: predicting actual rental duration")
    st.dataframe(res["metrics"], hide_index=True)
    if res["best_params"]:
        st.success(f"Tuned Random Forest: {res['best_params']} (CV MAE {res['tuned_cv']:.3f})")
    rfm = res["metrics"].set_index("Model")
    useful = (rfm.loc["Random Forest", "MAE (test)"] < rfm.drop("Random Forest")["MAE (test)"].min() and
              rfm.loc["Random Forest", "RMSE (test)"] < rfm.drop("Random Forest")["RMSE (test)"].min())
    (st.success if useful else st.warning)(
        "The Random Forest beats all baselines on MAE and RMSE, so it is useful by the proposal's criterion." if useful
        else "The Random Forest does NOT beat every baseline on both MAE and RMSE. By the proposal's criterion it is "
             "not yet shown to be useful. Report this honestly.")
    a, b_ = st.columns(2)
    with a:
        sc = pd.DataFrame({"Actual": res["y_te"], "Predicted": res["pred_rf"]})
        fig = px.scatter(sc, x="Actual", y="Predicted", opacity=0.5, title="Predicted vs actual (test set)")
        mx = float(max(sc.max()))
        fig.add_shape(type="line", x0=0, y0=0, x1=mx, y1=mx, line=dict(dash="dash", color="gray"))
        st.plotly_chart(fig, width="stretch")
    with b_:
        imp = res["importance"].sort_values().reset_index()
        imp.columns = ["Feature", "Increase in MAE when shuffled"]
        st.plotly_chart(px.bar(imp, x="Increase in MAE when shuffled", y="Feature", orientation="h",
                               title="Permutation importance"), width="stretch")
    st.subheader("K-Means clustering of vehicle-month profiles")
    a, b_ = st.columns(2)
    a.plotly_chart(px.line(k_scores, x="k", y="inertia", markers=True, title="Elbow (inertia)"), width="stretch")
    b_.plotly_chart(px.line(k_scores, x="k", y="silhouette", markers=True, title="Silhouette score"), width="stretch")
    st.caption(f"Best silhouette at k = {best_k}. Currently showing k = {k_choice} (change it in the sidebar).")
    prof = vm_all.groupby("cluster_name")[FEATS].mean().round(2)
    prof.insert(0, "vehicle_months", vm_all.groupby("cluster_name").size())
    st.dataframe(prof.sort_values("utilization", ascending=False))

# ============================ TAB 3: VISUALIZATION ============================
with tabs[2]:
    a, b_ = st.columns(2)
    with a:
        st.plotly_chart(px.box(fcomp, x="vehicle_type", y=TARGET, title="Duration by vehicle type"), width="stretch")
    with b_:
        vu = vm.groupby("vehicle_id")["utilization"].mean().reset_index().sort_values("utilization", ascending=False)
        st.plotly_chart(px.bar(vu, x="vehicle_id", y="utilization", title="Average utilization per vehicle"), width="stretch")
    st.plotly_chart(px.scatter(vm.assign(month=vm["month"].astype(str)), x="utilization", y="revenue_per_avail_day", color="cluster_name",
                               hover_data=["vehicle_id", "month"], title="Vehicle-month clusters"), width="stretch")
    st.subheader("Availability calendar")
    months_av = sorted(fcomp["pickup_date"].dt.to_period("M").unique())
    pick = st.selectbox("Month", months_av, index=len(months_av) - 1)
    days = pd.date_range(pick.start_time, pick.end_time.normalize(), freq="D")
    vehs = sorted(fcomp["vehicle_id"].unique())
    mat = pd.DataFrame(0, index=vehs, columns=[d.day for d in days])
    for _, r in fcomp.iterrows():
        for d in pd.date_range(r["pickup_date"], r["pickup_date"] + pd.Timedelta(days=int(r[TARGET]) - 1)):
            if d in days:
                mat.loc[r["vehicle_id"], d.day] = 1
    fig = px.imshow(mat, color_continuous_scale=["#e8f5e9", "#c62828"], aspect="auto",
                    labels=dict(x="Day of month", y="Vehicle", color="Rented"), title=f"Rented days, {pick} (red = rented)")
    fig.update_coloraxes(showscale=False)
    st.plotly_chart(fig, width="stretch")
    st.subheader("Drill-down: vehicle to booking")
    v = st.selectbox("Vehicle", vehs)
    st.dataframe(fcomp[fcomp["vehicle_id"] == v][["booking_id", "customer_type", "rental_purpose", "pickup_date",
                                                  "booked_days", TARGET, "total_amount"]], hide_index=True)

# ============================ TAB 4: INSIGHTS ============================
with tabs[3]:
    st.subheader("What the results say, in plain language")
    top = res["importance"].head(3).index.tolist()
    st.markdown(f"- **Most influential factors for actual duration:** {', '.join(top)}. "
                "A larger bar in the importance chart means the model's error grows more when that factor is scrambled.")
    over = (fcomp[TARGET] > fcomp["booked_days"]).mean()
    early = (fcomp[TARGET] < fcomp["booked_days"]).mean()
    st.markdown(f"- **Late vs early returns:** {over:.0%} of rentals ran longer than booked and {early:.0%} ended earlier. "
                "This is why availability based only on booked days can be wrong.")
    by_c = fcomp.assign(over=fcomp[TARGET] > fcomp["booked_days"]).groupby("customer_type")["over"].mean().sort_values(ascending=False)
    st.markdown(f"- **Customer type most likely to return late:** {by_c.index[0]} ({by_c.iloc[0]:.0%} of their rentals).")
    st.markdown("- **What each cluster means:**")
    for name, row in vm_all.groupby("cluster_name")[FEATS].mean().sort_values("utilization", ascending=False).iterrows():
        st.markdown(f"  - **{name}**: about {row['utilization']:.0%} utilization, {row['n_bookings']:.1f} bookings per month, "
                    f"{row['idle_days']:.0f} idle days, PHP {row['revenue_per_avail_day']:,.0f} revenue per available day.")
    if using_demo:
        st.caption("These insights come from synthetic demo data and are not real findings.")

# ============================ TAB 5: DECISION SUPPORT ============================
with tabs[4]:
    st.subheader("Booking estimator")
    vlist = sorted(veh_info.index)
    with st.form("estimator"):
        c1, c2, c3 = st.columns(3)
        vsel = c1.selectbox("Vehicle", vlist)
        pdate = c1.date_input("Pickup date", pd.Timestamp(comp["pickup_date"].max()).date() + pd.Timedelta(days=1))
        booked = c1.number_input("Booked days", 1, 30, 3)
        cust = c2.selectbox("Customer type", sorted(comp["customer_type"].unique()))
        purp = c2.selectbox("Rental purpose", sorted(comp["rental_purpose"].unique()))
        drv = c2.selectbox("With driver", ["No", "Yes"])
        lead = c3.number_input("Lead time (days between booking and pickup)", 0, 90, 3)
        go = c3.form_submit_button("Estimate return")
    if go:
        vi = veh_info.loc[vsel]
        booking = {"vehicle_type": vi["vehicle_type"], "vehicle_age_band": vi["vehicle_age_band"],
                   "transmission": vi["transmission"], "customer_type": cust, "rental_purpose": purp,
                   "with_driver": drv, "seats": int(vi["seats"]), "booked_days": int(booked), "lead_days": int(lead)}
        pr = predict_range(res["final"], pdate, booking)
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted duration", f"{pr['mean']:.1f} days", f"booked {booked}")
        m2.metric("Expected return", f"{pr['expected_return']:%b %d, %Y}")
        m3.metric("Latest likely return", f"{pr['latest']:%b %d, %Y}")
        st.info(f"Typical range: {pr['p10']:.1f} to {pr['p90']:.1f} days (earliest {pr['earliest']:%b %d}). "
                f"Suggested earliest next booking for {vsel}: **{(pr['latest'] + pd.Timedelta(days=1)):%b %d, %Y}** "
                "(day after the latest likely return, leaving a buffer).")
    st.subheader("Vehicle recommendations")
    st.dataframe(fsummary, hide_index=True)
    st.subheader("Suggested maintenance windows")
    mdem = comp.groupby(comp["pickup_date"].dt.month)[TARGET].sum()
    ddem = comp.groupby("pickup_dow")[TARGET].sum()
    mn = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}
    low_m = [mn[m] for m in mdem.sort_values().index[:3]]
    st.markdown(f"- Lowest-demand months in the data: **{', '.join(low_m)}**. Schedule long servicing then.")
    st.markdown(f"- Lowest-demand pickup day of the week: **{ddem.idxmin()}**. Use it for short checks.")
    st.caption("Based on rented days in the loaded data. Confirm with owners before applying.")

# ============================ TAB 6: REPORTS ============================
with tabs[5]:
    st.subheader("Downloadable reports")
    monthly = vm.assign(month=vm["month"].astype(str)).groupby("month").agg(
        bookings=("n_bookings", "sum"), rented_days=("rented_days", "sum"), revenue=("revenue", "sum"),
        avg_utilization=("utilization", "mean")).round(2).reset_index()
    st.markdown("**Monthly utilization summary**")
    st.dataframe(monthly, hide_index=True)
    c1, c2, c3 = st.columns(3)
    c1.download_button("Monthly summary (CSV)", monthly.to_csv(index=False), "monthly_utilization.csv", "text/csv")
    c2.download_button("Vehicle summary (CSV)", fsummary.to_csv(index=False), "vehicle_utilization_summary.csv", "text/csv")
    c3.download_button("Model metrics (CSV)", res["metrics"].to_csv(index=False), "model_metrics.csv", "text/csv")
    try:
        pdf = make_pdf("Car Rental Utilization and Availability Report",
                       [("Monthly utilization", monthly), ("Vehicle summary", fsummary.drop(columns=["recommendation"])),
                        ("Model metrics", res["metrics"])])
        st.download_button("Full report (PDF)", pdf, "car_rental_report.pdf", "application/pdf")
    except ImportError:
        st.caption("Install reportlab to enable the PDF report.")
    if using_demo:
        st.caption("Reports from demo mode contain synthetic data. Do not submit them as real results.")
