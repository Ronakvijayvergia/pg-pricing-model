"""
Log-Linear Pricing Model — Streamlit Application
=================================================
Automates the CBA (Cost-Benefit Analysis) Log-Linear Pricing workflow
for CPG brand pricing analysis.

Modules
-------
1. Data Ingestion & Smart Validation
2. Interactive Variable Mapping
3. Statistical Engine (OLS Regression) — Base + Competitive Aggregate
4. Pricing Corridor Visualization
5. Diagnostics & Outlier Analysis
"""

import io
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import scipy.stats as stats
import streamlit as st
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tools import add_constant

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CPG Log-Linear Pricing Model",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

PASS_COLOR = "#28a745"
FAIL_COLOR = "#dc3545"
WARN_COLOR = "#ffc107"

# ─────────────────────────────────────────────────────────────────────
# Utility helpers
# ─────────────────────────────────────────────────────────────────────

def _metric_badge(label: str, value, passed: bool) -> str:
    """Return an HTML badge for a pass/fail metric."""
    color = PASS_COLOR if passed else FAIL_COLOR
    icon = "✅" if passed else "❌"
    return (
        f"<div style='padding:10px 16px;border-left:4px solid {color};"
        f"background:{color}11;border-radius:6px;margin-bottom:8px'>"
        f"<strong>{icon} {label}</strong><br/>"
        f"<span style='font-size:1.15em'>{value}</span></div>"
    )


def iqr_outlier_flags(series: pd.Series) -> pd.Series:
    """Flag potential (1.5×IQR) and problematic (3×IQR) outliers."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower_pot, upper_pot = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    lower_prob, upper_prob = q1 - 3.0 * iqr, q3 + 3.0 * iqr
    flags = pd.Series("Normal", index=series.index)
    flags[(series < lower_pot) | (series > upper_pot)] = "Potential Outlier"
    flags[(series < lower_prob) | (series > upper_prob)] = "Problematic Outlier"
    return flags


def solve_corridor_price(
    intercept: float,
    own_beta: float,
    comp_betas: Dict[str, float],
    comp_means: Dict[str, float],
    target_ln_y: float,
) -> float:
    """
    Solve the Log-Linear equation for the Own Brand price:

        ln(Y) = intercept + own_beta * ln(x_own) + Σ comp_beta_i * ln(x_comp_i)

    Rearrange for x_own:

        ln(x_own) = (target_ln_y - intercept - Σ comp_beta_i * ln(x_comp_i)) / own_beta
        x_own     = exp(ln(x_own))

    For competitor corridors the same logic applies with own price held constant.
    """
    sum_comp = sum(
        comp_betas[var] * np.log(comp_means[var]) for var in comp_betas
    )
    ln_x_own = (target_ln_y - intercept - sum_comp) / own_beta
    return np.exp(ln_x_own)


def solve_corridor_comp(
    intercept: float,
    own_beta: float,
    own_mean: float,
    comp_beta: float,
    other_comp_betas: Dict[str, float],
    other_comp_means: Dict[str, float],
    target_ln_y: float,
) -> float:
    """Solve for a single competitor brand price, holding everything else at means."""
    sum_others = own_beta * np.log(own_mean) + sum(
        other_comp_betas[v] * np.log(other_comp_means[v]) for v in other_comp_betas
    )
    ln_x_comp = (target_ln_y - intercept - sum_others) / comp_beta
    return np.exp(ln_x_comp)


def solve_corridor_agg_index(
    intercept: float,
    beta: float,
    target_ln_y: float,
) -> float:
    """Solve for the Competitive Aggregate Index from the aggregate model."""
    ln_idx = (target_ln_y - intercept) / beta
    return np.exp(ln_idx)


# ─────────────────────────────────────────────────────────────────────
# SECTION 0 — Header
# ─────────────────────────────────────────────────────────────────────
st.markdown(
    "<h1 style='text-align:center'>📊 CPG Log-Linear Pricing Model</h1>"
    "<p style='text-align:center;color:gray'>CBA-Automated Econometric Pricing Engine</p>",
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────
# SECTION 1 — Data Ingestion & Smart Validation
# ─────────────────────────────────────────────────────────────────────
st.sidebar.header("① Data Ingestion")

uploaded = st.sidebar.file_uploader(
    "Upload pricing data (.csv or .xlsx)", type=["csv", "xlsx"]
)

if uploaded is None:
    st.info(
        "**Getting started:** Upload a CSV or Excel file containing time-series pricing data "
        "(Volume Share, Own Brand Price, Competitor Prices) using the sidebar."
    )
    st.stop()

# Read data
if uploaded.name.endswith(".csv"):
    df_raw = pd.read_csv(uploaded)
else:
    df_raw = pd.read_excel(uploaded, engine="openpyxl")

st.sidebar.success(f"Loaded **{uploaded.name}** — {df_raw.shape[0]} rows × {df_raw.shape[1]} cols")

# ── Time-series granularity ──────────────────────────────────────────
freq = st.sidebar.radio(
    "Data frequency", ["Auto-detect", "Weekly", "Monthly"], horizontal=True
)

if freq == "Auto-detect":
    detected = "Weekly" if df_raw.shape[0] >= 52 else "Monthly"
    st.sidebar.info(f"Auto-detected: **{detected}** ({df_raw.shape[0]} rows)")
else:
    detected = freq

MIDPOINT_ROWS = 24 if detected == "Weekly" else 6
st.sidebar.caption(f"Mid-point window: last **{MIDPOINT_ROWS}** rows")

# ── Data integrity checks ────────────────────────────────────────────
numeric_cols = df_raw.select_dtypes(include="number").columns.tolist()

with st.expander("🔍 Data Integrity Report", expanded=True):
    issues: List[str] = []

    # Negative values
    for col in numeric_cols:
        neg_count = (df_raw[col] < 0).sum()
        if neg_count > 0:
            issues.append(
                f"⚠️ **{col}** has **{neg_count}** negative value(s) — inform CMK Manager."
            )

    # Zero prices
    for col in numeric_cols:
        zero_count = (df_raw[col] == 0).sum()
        if zero_count > 0:
            issues.append(
                f"⚠️ **{col}** has **{zero_count}** zero value(s) — possible promo price. "
                "Confirm inclusion with CMK Manager."
            )

    # Decimal places
    for col in numeric_cols:
        if df_raw[col].dropna().apply(lambda v: v == int(v)).all():
            issues.append(
                f"ℹ️ **{col}** appears rounded to whole numbers — "
                "request data with ≥2 decimal places per CBA protocol."
            )

    # Missing values
    for col in df_raw.columns:
        miss = df_raw[col].isna().sum()
        if miss > 0:
            issues.append(
                f"⚠️ **{col}** has **{miss}** missing value(s) — inform CMK Manager."
            )

    # Sample-size ratio
    if len(numeric_cols) > 0 and df_raw.shape[0] < max(100, 20 * len(numeric_cols)):
        issues.append(
            f"⚠️ Sample-size ratio ({df_raw.shape[0]}:{len(numeric_cols)}) below CBA "
            "threshold (min 1:20, n≥100). Inform Statistician."
        )

    if issues:
        for msg in issues:
            st.markdown(msg)
    else:
        st.success("All integrity checks passed.")

    st.dataframe(df_raw.head(20), use_container_width=True)

# ─────────────────────────────────────────────────────────────────────
# SECTION 2 — Interactive Variable Mapping
# ─────────────────────────────────────────────────────────────────────
st.sidebar.header("② Variable Mapping")

dep_var = st.sidebar.selectbox("Dependent Variable (Volume Share)", numeric_cols)
own_price = st.sidebar.selectbox(
    "Own Brand Price",
    [c for c in numeric_cols if c != dep_var],
)

remaining = [c for c in numeric_cols if c not in (dep_var, own_price)]
comp_prices = st.sidebar.multiselect(
    "Competitor Brand Prices", remaining, default=remaining[:2] if len(remaining) >= 2 else remaining
)

if not comp_prices:
    st.warning("Select at least one competitor brand price.")
    st.stop()

# Competitor Volume Shares — for Competitive Aggregate model
st.sidebar.header("③ Competitor Volume Shares")
st.sidebar.caption("Select the Volume Share columns that correspond to each competitor price selected above.")

comp_vol_shares: Dict[str, str] = {}
available_for_vol = [c for c in numeric_cols if c not in ([dep_var, own_price] + comp_prices)]

for cp in comp_prices:
    vs = st.sidebar.selectbox(
        f"Vol Share for {cp}",
        ["(none)"] + available_for_vol,
        key=f"vs_{cp}",
    )
    if vs != "(none)":
        comp_vol_shares[cp] = vs

# ── Log transformation ───────────────────────────────────────────────
all_vars = [dep_var, own_price] + comp_prices
df = df_raw[all_vars].dropna().copy()
# also bring in comp vol shares if available
for cp, vs in comp_vol_shares.items():
    if vs in df_raw.columns:
        df[vs] = df_raw[vs]
df = df.dropna()

# Guard: all values must be > 0 for log
for col in all_vars:
    if (df[col] <= 0).any():
        st.error(
            f"Column **{col}** contains zero or negative values — cannot apply ln(). "
            "Clean data before proceeding."
        )
        st.stop()

for col in all_vars:
    df[f"ln_{col}"] = np.log(df[col])

st.success(f"Log-transformed variables created for **{len(all_vars)}** columns ({df.shape[0]} usable rows).")

# ─────────────────────────────────────────────────────────────────────
# SECTION 3A — Base (Individual) Log-Linear OLS Model
# ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.header("A. Base (Individual) Log-Linear Model")

y = df[f"ln_{dep_var}"]
X_cols = [f"ln_{own_price}"] + [f"ln_{c}" for c in comp_prices]
X = add_constant(df[X_cols])

model = OLS(y, X).fit()

# ── Guardrail dashboard ─────────────────────────────────────────────
adj_r2 = model.rsquared_adj
f_pval = model.f_pvalue
root_mse = np.sqrt(model.mse_resid)

vif_data = pd.DataFrame({
    "Variable": X_cols,
    "VIF": [
        variance_inflation_factor(X.values, i + 1)  # skip const at 0
        for i in range(len(X_cols))
    ],
})
max_vif = vif_data["VIF"].max()

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(
        _metric_badge("Adj. R²", f"{adj_r2:.4f}", adj_r2 > 0.60),
        unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        _metric_badge("F-test p-value", f"{f_pval:.2e}", f_pval <= 0.05),
        unsafe_allow_html=True,
    )
with col3:
    st.markdown(
        _metric_badge("Root MSE", f"{root_mse:.4f}", root_mse < 5),
        unsafe_allow_html=True,
    )
with col4:
    st.markdown(
        _metric_badge("Max VIF", f"{max_vif:.2f}", max_vif < 4.5),
        unsafe_allow_html=True,
    )

# ── Sign checks ─────────────────────────────────────────────────────
own_coeff = model.params[f"ln_{own_price}"]
sign_warnings: List[str] = []
if own_coeff > 0:
    sign_warnings.append(
        f"⚠️ Own Brand coefficient ({own_coeff:+.4f}) is **positive** — expected negative."
    )
for cp in comp_prices:
    cp_coeff = model.params[f"ln_{cp}"]
    if cp_coeff < 0:
        sign_warnings.append(
            f"⚠️ Competitor **{cp}** coefficient ({cp_coeff:+.4f}) is **negative** — expected positive."
        )

if sign_warnings:
    with st.expander("⚠️ Coefficient Sign Warnings", expanded=True):
        for w in sign_warnings:
            st.markdown(w)
else:
    st.success("All coefficient signs are as expected (Own < 0, Competitors > 0).")

# ── Regression summary ──────────────────────────────────────────────
with st.expander("📋 Full OLS Regression Summary"):
    st.text(model.summary().as_text())

# VIF table
with st.expander("📐 Variance Inflation Factors"):
    vif_data["Status"] = vif_data["VIF"].apply(
        lambda v: "✅ Pass" if v < 4.5 else "❌ Fail"
    )
    st.dataframe(vif_data, use_container_width=True, hide_index=True)

# ── Elasticities (Base Model) ───────────────────────────────────────
with st.expander("📈 Price Elasticities — Base Model"):
    st.markdown(
        "In a Log-Linear model the coefficients **are** the elasticities:\n\n"
        r"$$\ln(Y) = \beta_0 + \beta_1 \ln(X_1) + \dots$$"
        "\n\nA 1 % increase in $X_i$ leads to a $\\beta_i$ % change in Volume Share."
    )
    elas = model.params.drop("const").to_frame("Elasticity")
    elas.index = elas.index.str.replace("ln_", "", regex=False)
    elas["Interpretation"] = elas["Elasticity"].apply(
        lambda e: f"{'↑' if e > 0 else '↓'} {abs(e):.3f}% ΔVolShare per 1% ΔPrice"
    )
    st.dataframe(elas, use_container_width=True)

# ── Durbin-Watson ────────────────────────────────────────────────────
dw = durbin_watson(model.resid)
dw_pass = 1.5 <= dw <= 2.5
with st.expander("🔁 Autocorrelation — Durbin-Watson Test"):
    st.markdown(
        _metric_badge("Durbin-Watson", f"{dw:.3f}  (ideal: 1.5–2.5)", dw_pass),
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────────────────────────────
# SECTION 3B — Competitive Aggregate Index Model
# ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.header("B. Competitive Aggregate Index Model")

if len(comp_vol_shares) < len(comp_prices):
    st.warning(
        "Map a Volume Share column for **each** competitor in the sidebar "
        "to build the Competitive Aggregate model."
    )
    agg_model = None
else:
    # Step 1: Competitive Aggregate Price
    numerator = sum(df[comp_vol_shares[cp]] * df[cp] for cp in comp_prices)
    denominator = sum(df[comp_vol_shares[cp]] for cp in comp_prices)
    df["CompAggPrice"] = numerator / denominator

    # Step 2: Competitive Aggregate Index
    df["CompAggIndex"] = df[own_price] / df["CompAggPrice"]

    # Step 3: Log transform
    if (df["CompAggIndex"] <= 0).any():
        st.error("Competitive Aggregate Index contains non-positive values.")
        agg_model = None
    else:
        df["ln_CompAggIndex"] = np.log(df["CompAggIndex"])

        y_agg = df[f"ln_{dep_var}"]
        X_agg = add_constant(df[["ln_CompAggIndex"]])
        agg_model = OLS(y_agg, X_agg).fit()

        agg_r2 = agg_model.rsquared_adj
        agg_fpval = agg_model.f_pvalue
        agg_rmse = np.sqrt(agg_model.mse_resid)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                _metric_badge("Adj. R²", f"{agg_r2:.4f}", agg_r2 > 0.60),
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                _metric_badge("F-test p-value", f"{agg_fpval:.2e}", agg_fpval <= 0.05),
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                _metric_badge("Root MSE", f"{agg_rmse:.4f}", agg_rmse < 5),
                unsafe_allow_html=True,
            )

        agg_beta = agg_model.params["ln_CompAggIndex"]
        if agg_beta > 0:
            st.warning(
                f"⚠️ Aggregate Index coefficient ({agg_beta:+.4f}) is positive — "
                "expected negative (higher index → lower share)."
            )

        with st.expander("📋 Competitive Aggregate OLS Summary"):
            st.text(agg_model.summary().as_text())

        # Durbin-Watson for aggregate
        dw_agg = durbin_watson(agg_model.resid)
        with st.expander("🔁 Autocorrelation — Durbin-Watson (Aggregate)"):
            st.markdown(
                _metric_badge("Durbin-Watson", f"{dw_agg:.3f}", 1.5 <= dw_agg <= 2.5),
                unsafe_allow_html=True,
            )

# ─────────────────────────────────────────────────────────────────────
# SECTION 4 — Pricing Corridor
# ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.header("C. Pricing Corridors")

tail = df.tail(MIDPOINT_ROWS)

# ── Base Model Corridor ─────────────────────────────────────────────
st.subheader("Base Model Corridor")

means_own = tail[own_price].mean()
means_comp = {cp: tail[cp].mean() for cp in comp_prices}

# Predicted ln(Y) at mid-point averages
ln_y_pred_base = model.params["const"] + model.params[f"ln_{own_price}"] * np.log(means_own)
for cp in comp_prices:
    ln_y_pred_base += model.params[f"ln_{cp}"] * np.log(means_comp[cp])
y_pred_base = np.exp(ln_y_pred_base)

actual_y_mean = tail[dep_var].mean()

st.markdown(
    f"**Predicted Volume Share at P{MIDPOINT_ROWS} averages:** {y_pred_base:.3f}  |  "
    f"**Actual P{MIDPOINT_ROWS} average:** {actual_y_mean:.3f}"
)

# Build corridor table — Own Brand
shifts = [(-1.0, "−1.0"), (-0.5, "−0.5"), (0.0, "Mid-point"), (+0.5, "+0.5"), (+1.0, "+1.0")]
corridor_rows: List[dict] = []
for delta, label in shifts:
    target_y = y_pred_base + delta
    target_ln_y = np.log(target_y) if target_y > 0 else np.nan
    if np.isnan(target_ln_y):
        corridor_rows.append({
            "Scenario": label,
            "Target Vol Share": target_y,
            f"{own_price} Price": "N/A",
        })
        continue

    price_own = solve_corridor_price(
        intercept=model.params["const"],
        own_beta=model.params[f"ln_{own_price}"],
        comp_betas={f"ln_{cp}": model.params[f"ln_{cp}"] for cp in comp_prices},
        comp_means={f"ln_{cp}": means_comp[cp] for cp in comp_prices},
        target_ln_y=target_ln_y,
    )
    row = {"Scenario": label, "Target Vol Share": round(target_y, 3), f"{own_price}": round(price_own, 4)}

    # Competitor corridors
    for cp in comp_prices:
        other_comp_betas = {f"ln_{c}": model.params[f"ln_{c}"] for c in comp_prices if c != cp}
        other_comp_means = {f"ln_{c}": means_comp[c] for c in comp_prices if c != cp}
        price_cp = solve_corridor_comp(
            intercept=model.params["const"],
            own_beta=model.params[f"ln_{own_price}"],
            own_mean=means_own,
            comp_beta=model.params[f"ln_{cp}"],
            other_comp_betas=other_comp_betas,
            other_comp_means=other_comp_means,
            target_ln_y=target_ln_y,
        )
        row[cp] = round(price_cp, 4)
    corridor_rows.append(row)

corridor_base = pd.DataFrame(corridor_rows)
st.dataframe(corridor_base, use_container_width=True, hide_index=True)

# Corridor chart
fig_corr = go.Figure()
price_cols_corr = [c for c in corridor_base.columns if c not in ("Scenario", "Target Vol Share")]
for pc in price_cols_corr:
    vals = pd.to_numeric(corridor_base[pc], errors="coerce")
    fig_corr.add_trace(go.Bar(
        x=corridor_base["Scenario"],
        y=vals,
        name=pc,
        text=vals.round(3),
        textposition="outside",
    ))
fig_corr.update_layout(
    title="Base Model — Price Corridor",
    barmode="group",
    yaxis_title="Price",
    xaxis_title="ΔVolume Share from Mid-point",
    template="plotly_white",
    height=420,
)
st.plotly_chart(fig_corr, use_container_width=True)

# ── Competitive Aggregate Corridor ───────────────────────────────────
if agg_model is not None:
    st.subheader("Competitive Aggregate Index Corridor")

    mean_agg_idx = tail["CompAggIndex"].mean()
    ln_y_pred_agg = agg_model.params["const"] + agg_model.params["ln_CompAggIndex"] * np.log(mean_agg_idx)
    y_pred_agg = np.exp(ln_y_pred_agg)

    st.markdown(
        f"**Predicted Vol Share (Agg model):** {y_pred_agg:.3f}  |  "
        f"**P{MIDPOINT_ROWS} Agg Index mean:** {mean_agg_idx:.4f}"
    )

    agg_rows: List[dict] = []
    for delta, label in shifts:
        target_y = y_pred_agg + delta
        target_ln_y = np.log(target_y) if target_y > 0 else np.nan
        if np.isnan(target_ln_y):
            agg_rows.append({"Scenario": label, "Target Vol Share": target_y, "CompAggIndex": "N/A"})
            continue
        idx_val = solve_corridor_agg_index(
            intercept=agg_model.params["const"],
            beta=agg_model.params["ln_CompAggIndex"],
            target_ln_y=target_ln_y,
        )
        # Derive Own Price from Index: Own = Index × CompAggPrice
        own_from_idx = idx_val * tail["CompAggPrice"].mean()
        agg_rows.append({
            "Scenario": label,
            "Target Vol Share": round(target_y, 3),
            "CompAggIndex": round(idx_val, 4),
            f"Implied {own_price}": round(own_from_idx, 4),
        })

    corridor_agg = pd.DataFrame(agg_rows)
    st.dataframe(corridor_agg, use_container_width=True, hide_index=True)

    fig_agg = go.Figure()
    fig_agg.add_trace(go.Bar(
        x=corridor_agg["Scenario"],
        y=pd.to_numeric(corridor_agg["CompAggIndex"], errors="coerce"),
        name="Comp Agg Index",
        marker_color="#636EFA",
        text=pd.to_numeric(corridor_agg["CompAggIndex"], errors="coerce").round(4),
        textposition="outside",
    ))
    if f"Implied {own_price}" in corridor_agg.columns:
        fig_agg.add_trace(go.Bar(
            x=corridor_agg["Scenario"],
            y=pd.to_numeric(corridor_agg[f"Implied {own_price}"], errors="coerce"),
            name=f"Implied {own_price}",
            marker_color="#EF553B",
            text=pd.to_numeric(corridor_agg[f"Implied {own_price}"], errors="coerce").round(4),
            textposition="outside",
        ))
    fig_agg.update_layout(
        title="Competitive Aggregate — Index Corridor",
        barmode="group",
        yaxis_title="Value",
        template="plotly_white",
        height=420,
    )
    st.plotly_chart(fig_agg, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────
# SECTION 5 — Diagnostics & Outlier Analysis
# ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.header("D. Diagnostics & Outlier Analysis")

tab_resid, tab_norm, tab_outlier, tab_scatter, tab_corr = st.tabs(
    ["Residual vs Fitted", "Normal Q-Q Plot", "Outlier Report", "Scatter Matrix", "Correlation Heatmap"]
)

# ── Residual vs Fitted ───────────────────────────────────────────────
with tab_resid:
    st.subheader("Residual vs. Fitted Values")
    st.caption(
        "Look for funnel patterns (heteroscedasticity). Ideally points are randomly "
        "scattered above and below zero with no systematic pattern."
    )
    fitted = model.fittedvalues
    resid_std = model.get_influence().resid_studentized_internal

    fig_res = px.scatter(
        x=fitted,
        y=resid_std,
        labels={"x": "Fitted Values (ln Y)", "y": "Studentized Residuals"},
        title="Residuals vs. Fitted — Base Model",
        template="plotly_white",
        opacity=0.6,
    )
    fig_res.add_hline(y=0, line_dash="dash", line_color="red")
    fig_res.add_hline(y=2, line_dash="dot", line_color="orange", annotation_text="+2σ")
    fig_res.add_hline(y=-2, line_dash="dot", line_color="orange", annotation_text="−2σ")
    fig_res.update_layout(height=450)
    st.plotly_chart(fig_res, use_container_width=True)

# ── Normal Q-Q Plot ──────────────────────────────────────────────────
with tab_norm:
    st.subheader("Normal Quantile (Q-Q) Plot")
    st.caption("Points should fall approximately along the 45° line for normal residuals.")
    resid_sorted = np.sort(model.resid)
    theoretical_q = stats.norm.ppf(
        np.arange(1, len(resid_sorted) + 1) / (len(resid_sorted) + 1)
    )
    fig_qq = px.scatter(
        x=theoretical_q,
        y=resid_sorted,
        labels={"x": "Theoretical Quantiles", "y": "Sample Residuals"},
        title="Normal Q-Q Plot — Base Model Residuals",
        template="plotly_white",
        opacity=0.6,
    )
    qq_line_x = np.array([theoretical_q.min(), theoretical_q.max()])
    qq_line_y = np.mean(model.resid) + np.std(model.resid) * qq_line_x
    fig_qq.add_trace(
        go.Scatter(x=qq_line_x, y=qq_line_y, mode="lines", name="45° ref", line=dict(dash="dash", color="red"))
    )
    fig_qq.update_layout(height=450)
    st.plotly_chart(fig_qq, use_container_width=True)

# ── Outlier Report ───────────────────────────────────────────────────
with tab_outlier:
    st.subheader("Univariate Outlier Flags (IQR Method)")
    st.caption(
        "**CBA Policy:** Observations should **not** be removed unless explicitly "
        "requested by the client/CMK Manager."
    )
    outlier_df = pd.DataFrame(index=df.index)
    for col in all_vars:
        outlier_df[col] = iqr_outlier_flags(df[col])

    n_potential = (outlier_df == "Potential Outlier").sum().sum()
    n_problem = (outlier_df == "Problematic Outlier").sum().sum()
    st.markdown(
        f"**Potential outliers:** {n_potential}  |  **Problematic outliers:** {n_problem}"
    )
    st.dataframe(outlier_df.style.map(
        lambda v: "background-color:#fff3cd" if v == "Potential Outlier"
        else ("background-color:#f8d7da" if v == "Problematic Outlier" else ""),
    ), use_container_width=True)

    # Influential observations
    st.subheader("Influential Observations (Cook's Distance)")
    influence = model.get_influence()
    cooks_d = influence.cooks_distance[0]
    thresh_cooks = 4 / len(cooks_d)
    influential_idx = np.where(cooks_d > thresh_cooks)[0]

    fig_cook = px.bar(
        x=list(range(len(cooks_d))),
        y=cooks_d,
        labels={"x": "Observation", "y": "Cook's Distance"},
        title="Cook's Distance per Observation",
        template="plotly_white",
    )
    fig_cook.add_hline(y=thresh_cooks, line_dash="dash", line_color="red", annotation_text=f"4/n = {thresh_cooks:.4f}")
    fig_cook.update_layout(height=380)
    st.plotly_chart(fig_cook, use_container_width=True)

    pct_influential = 100 * len(influential_idx) / len(cooks_d)
    st.markdown(
        f"**{len(influential_idx)}** observations ({pct_influential:.1f}%) exceed the Cook's D threshold. "
        f"{'⚠️ >5 % — consult CMK Manager.' if pct_influential > 5 else '✅ Within acceptable range.'}"
    )

# ── Scatter Matrix ───────────────────────────────────────────────────
with tab_scatter:
    st.subheader("Scatter Plots — ln(Volume Share) vs. ln(Prices)")
    for col in X_cols:
        fig_sc = px.scatter(
            df, x=col, y=f"ln_{dep_var}",
            trendline="ols",
            title=f"ln({dep_var}) vs. {col}",
            template="plotly_white",
            opacity=0.5,
        )
        fig_sc.update_layout(height=350)
        st.plotly_chart(fig_sc, use_container_width=True)

# ── Correlation Heatmap ──────────────────────────────────────────────
with tab_corr:
    st.subheader("Correlation Matrix — Log-Transformed Variables")
    ln_cols = [f"ln_{dep_var}"] + X_cols
    corr_mat = df[ln_cols].corr()
    fig_heat = px.imshow(
        corr_mat,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        title="Correlation Heatmap",
        template="plotly_white",
    )
    fig_heat.update_layout(height=500)
    st.plotly_chart(fig_heat, use_container_width=True)

    high_corr = []
    for i in range(len(X_cols)):
        for j in range(i + 1, len(X_cols)):
            r = corr_mat.loc[X_cols[i], X_cols[j]]
            if abs(r) > 0.80:
                high_corr.append(f"⚠️ **{X_cols[i]}** ↔ **{X_cols[j]}**: r = {r:.3f} — multicollinearity risk.")
    if high_corr:
        for hc in high_corr:
            st.markdown(hc)

# ─────────────────────────────────────────────────────────────────────
# SECTION 6 — Data Download
# ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.header("E. Export Results")

# Prepare an Excel workbook with all results
output = io.BytesIO()
with pd.ExcelWriter(output, engine="openpyxl") as writer:
    df.to_excel(writer, sheet_name="Transformed Data", index=False)
    corridor_base.to_excel(writer, sheet_name="Base Corridor", index=False)
    if agg_model is not None:
        corridor_agg.to_excel(writer, sheet_name="Agg Corridor", index=False)
    # Elasticities
    elas.to_excel(writer, sheet_name="Elasticities")
    # VIF
    vif_data.to_excel(writer, sheet_name="VIF", index=False)
    # Summary stats
    df[all_vars].describe().to_excel(writer, sheet_name="Descriptive Stats")

st.download_button(
    "📥 Download Full Results (.xlsx)",
    data=output.getvalue(),
    file_name="PG_Pricing_Model_Results.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)

st.caption(
    "📌 *CBA Log-Linear Pricing Models — Internal Use Only.*"
)
