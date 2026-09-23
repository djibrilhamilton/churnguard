"""
dashboard/app.py
Run: streamlit run dashboard/app.py  (from the project root)
"""

import os, sys, json
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ── Make 'src' importable when launched from project root ────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
MODELS = os.path.join(ROOT, "models")

from src.data_loader   import load_data
from src.preprocessing import preprocess_data, get_X_y
from src.business      import (
    build_predictions_df, compute_business_impact, retention_scenarios
)

# ════════════════════════════════════════════════════════════════
# CONFIG
# ════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="ChurnGuard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
.block-container { padding-top:1.6rem; padding-bottom:2rem; }

/* KPI cards */
.kpi{border-radius:12px;padding:20px 22px;color:#fff;
     box-shadow:0 4px 18px rgba(0,0,0,.14);}
.kpi-blue  {background:linear-gradient(135deg,#1B4F72,#2E86C1);}
.kpi-red   {background:linear-gradient(135deg,#922B21,#C0392B);}
.kpi-orange{background:linear-gradient(135deg,#784212,#E67E22);}
.kpi-green {background:linear-gradient(135deg,#145A32,#1E8449);}
.kpi-label {font-size:.72rem;text-transform:uppercase;
            letter-spacing:.1em;opacity:.82;margin-bottom:5px;}
.kpi-value {font-size:2rem;font-weight:700;line-height:1.1;}
.kpi-sub   {font-size:.76rem;opacity:.7;margin-top:4px;}

/* Page header */
.ph{font-size:1.75rem;font-weight:700;color:#1B4F72;
    border-bottom:3px solid #2E86C1;padding-bottom:6px;margin-bottom:2px;}

/* Risk badge inline */
.rb-high  {background:#C0392B;color:#fff;padding:2px 9px;
           border-radius:20px;font-size:.75rem;font-weight:600;}
.rb-med   {background:#E67E22;color:#fff;padding:2px 9px;
           border-radius:20px;font-size:.75rem;font-weight:600;}
.rb-low   {background:#1E8449;color:#fff;padding:2px 9px;
           border-radius:20px;font-size:.75rem;font-weight:600;}
</style>
""", unsafe_allow_html=True)

# ── Shared Plotly style ──────────────────────────────────────────
PB  = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
           margin=dict(l=0, r=10, t=16, b=0),
           font=dict(family="sans-serif", size=12))
GRID = dict(showgrid=True, gridcolor="#EEEEEE", gridwidth=1)

def kpi(label, value, sub, color="blue"):
    return (f'<div class="kpi kpi-{color}">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>'
            f'<div class="kpi-sub">{sub}</div></div>')


# ════════════════════════════════════════════════════════════════
# DATA & MODEL (cached)
# ════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner="Loading dataset…")
def _load_raw():
    return load_data()


@st.cache_resource(show_spinner="Loading model…")
def _load_artifacts():
    try:
        model     = joblib.load(os.path.join(MODELS, "xgb_model.pkl"))
        explainer = joblib.load(os.path.join(MODELS, "shap_explainer.pkl"))
        with open(os.path.join(MODELS, "feature_names.json"))  as f: feat = json.load(f)
        with open(os.path.join(MODELS, "metrics.json"))        as f: mets = json.load(f)
        with open(os.path.join(MODELS, "shap_importance.json")) as f: simp = json.load(f)
        return model, explainer, feat, mets, simp
    except FileNotFoundError:
        return None, None, None, None, None


# ── Boot ─────────────────────────────────────────────────────────
df_raw                              = _load_raw()
model, explainer, feat_names, mets, simp = _load_artifacts()

if model is None:
    st.error("⚠️ No trained model found. Run `python train.py` first.")
    st.code("python train.py")
    st.stop()

# Compute predictions once per session (fast: XGBoost on 7 k rows ≈ 50 ms)
if "preds" not in st.session_state:
    df_proc          = preprocess_data(df_raw)
    X_all, _         = get_X_y(df_proc)
    X_all            = X_all[feat_names]               # enforce column order
    proba            = model.predict_proba(X_all)[:, 1]
    st.session_state["preds"] = build_predictions_df(df_raw, proba)
    st.session_state["X_all"] = X_all

preds = st.session_state["preds"]
X_all = st.session_state["X_all"]


# ════════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🛡️ ChurnGuard")
    st.caption("Customer Intelligence Platform")
    st.divider()

    page = st.radio(
        "nav", label_visibility="collapsed",
        options=[
            "📊 Overview",
            "🚨 At-Risk Clients",
            "💰 Business Impact",
            "🔍 Customer Deep Dive",
        ],
    )

    st.divider()
    st.markdown("#### Model performance")
    xm = mets["XGBoost"]
    c1, c2 = st.columns(2)
    c1.metric("ROC-AUC",   f"{xm['roc_auc']:.3f}")
    c2.metric("F1 Score",  f"{xm['f1']:.3f}")
    c1.metric("Precision", f"{xm['precision']:.3f}")
    c2.metric("Recall",    f"{xm['recall']:.3f}")

    st.divider()
    st.caption(f"📦 IBM Telco Churn Dataset")
    st.caption(f"👥 {len(df_raw):,} customers · {len(feat_names)} features")


# ════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ════════════════════════════════════════════════════════════════
if page == "📊 Overview":
    st.markdown('<div class="ph">📊 Overview Dashboard</div>', unsafe_allow_html=True)
    st.markdown("Real-time churn intelligence across your entire customer base.")
    st.divider()

    biz = compute_business_impact(preds, threshold=0.50)

    # ── KPI cards ────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(kpi("Total customers",        f"{biz['total_customers']:,}",
                    "Active accounts"),        unsafe_allow_html=True)
    c2.markdown(kpi("At-risk customers",      f"{biz['n_at_risk']:,}",
                    f"{biz['pct_at_risk']:.1f}% of customer base", "red"),
                unsafe_allow_html=True)
    c3.markdown(kpi("Annual revenue at risk", f"${biz['revenue_at_risk']:,.0f}",
                    f"{biz['pct_revenue_at_risk']:.1f}% of total revenue", "orange"),
                unsafe_allow_html=True)
    c4.markdown(kpi("Avg monthly charges",    f"${df_raw['MonthlyCharges'].mean():.0f}",
                    "Per customer / month", "green"),
                unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Row 1 : Donut | Risk histogram ───────────────────────────
    cl, cr = st.columns([1, 2])

    with cl:
        st.markdown("#### Churn distribution")
        cnt = df_raw["Churn"].value_counts()
        fig = go.Figure(go.Pie(
            labels=["Retained", "Churned"],
            values=[cnt.get("No", 0), cnt.get("Yes", 0)],
            hole=0.60,
            marker_colors=["#2E86C1", "#C0392B"],
            textinfo="percent+label", textfont_size=13,
        ))
        fig.update_layout(height=290, showlegend=False, **PB)
        st.plotly_chart(fig, use_container_width=True)

    with cr:
        st.markdown("#### Risk score distribution")
        fig = px.histogram(
            preds, x="ChurnProbability", nbins=60,
            color_discrete_sequence=["#2E86C1"],
            labels={"ChurnProbability": "Churn probability", "count": "Customers"},
        )
        fig.add_vline(x=0.50, line_dash="dash", line_color="#C0392B",
                      annotation_text="Risk threshold (50%)",
                      annotation_position="top right",
                      annotation_font_color="#C0392B")
        fig.update_layout(height=290, bargap=0.04,
                          xaxis={**GRID, "title": "Churn probability"},
                          yaxis={**GRID, "title": "Customers"}, **PB)
        st.plotly_chart(fig, use_container_width=True)

    # ── Row 2 : Contract bar | Monthly charges violin ─────────────
    cl2, cr2 = st.columns(2)

    with cl2:
        st.markdown("#### Churn rate by contract type")
        ctr = (
            df_raw.groupby("Contract")["Churn"]
            .apply(lambda x: (x == "Yes").mean() * 100)
            .reset_index(name="ChurnRate")
            .sort_values("ChurnRate")
        )
        fig = px.bar(
            ctr, x="ChurnRate", y="Contract", orientation="h",
            color="ChurnRate",
            color_continuous_scale=[[0, "#1E8449"], [0.5, "#E67E22"], [1, "#C0392B"]],
            text=ctr["ChurnRate"].map("{:.1f}%".format),
            labels={"ChurnRate": "Churn rate (%)", "Contract": ""},
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(height=260, coloraxis_showscale=False,
                          xaxis={**GRID, "range": [0, 55]}, **PB)
        st.plotly_chart(fig, use_container_width=True)

    with cr2:
        st.markdown("#### Monthly charges by churn status")
        fig = px.violin(
            df_raw, x="Churn", y="MonthlyCharges",
            color="Churn",
            color_discrete_map={"No": "#2E86C1", "Yes": "#C0392B"},
            box=True, points=False,
            category_orders={"Churn": ["No", "Yes"]},
            labels={"MonthlyCharges": "Monthly charges ($)", "Churn": "Churned"},
        )
        fig.update_layout(height=260, showlegend=False,
                          yaxis={**GRID}, **PB)
        st.plotly_chart(fig, use_container_width=True)

    # ── SHAP feature importance ────────────────────────────────────
    st.markdown("#### 🔑 Top predictive features — SHAP importance")
    si_df = (
        pd.DataFrame(list(simp.items()), columns=["Feature", "Importance"])
        .sort_values("Importance")
        .tail(14)
    )
    si_df["Feature"] = si_df["Feature"].str.replace("_", " ", regex=False)
    fig = px.bar(
        si_df, x="Importance", y="Feature", orientation="h",
        color="Importance",
        color_continuous_scale=[[0, "#AED6F1"], [1, "#1B4F72"]],
        labels={"Importance": "Mean |SHAP value|", "Feature": ""},
    )
    fig.update_layout(height=400, coloraxis_showscale=False,
                      xaxis={**GRID}, **PB)
    st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════════════
# PAGE 2 — AT-RISK CLIENTS
# ════════════════════════════════════════════════════════════════
elif page == "🚨 At-Risk Clients":
    st.markdown('<div class="ph">🚨 At-Risk Clients</div>', unsafe_allow_html=True)
    st.markdown("Identify and prioritise customers most likely to churn.")
    st.divider()

    # Controls
    cc1, cc2 = st.columns([1, 2])
    with cc1:
        threshold = st.slider("Risk threshold", 0.30, 0.90, 0.50, 0.05)
    with cc2:
        risk_filter = st.multiselect(
            "Filter by risk level",
            ["🔴 High", "🟡 Medium", "🟢 Low"],
            default=["🔴 High", "🟡 Medium"],
        )

    at_risk = preds[preds["ChurnProbability"] >= threshold].copy()
    if risk_filter:
        at_risk = at_risk[at_risk["RiskLevel"].isin(risk_filter)]

    # Summary
    c1, c2, c3 = st.columns(3)
    c1.metric("At-risk customers",
              f"{len(at_risk):,}",
              f"{len(at_risk)/len(preds)*100:.1f}% of base")
    c2.metric("Avg risk score",
              f"{at_risk['ChurnProbability'].mean():.1%}" if len(at_risk) else "—")
    c3.metric("Annual revenue exposed",
              f"${at_risk['AnnualValue'].sum():,.0f}")

    st.markdown("<br>", unsafe_allow_html=True)

    # Top 10
    st.markdown("#### 🚨 Top 10 highest-risk customers")
    top10 = preds.nlargest(10, "ChurnProbability")[[
        "customerID", "ChurnProbability", "RiskLevel",
        "MonthlyCharges", "AnnualValue", "Contract", "tenure",
    ]].copy()
    top10["ChurnProbability"] = top10["ChurnProbability"].map("{:.1%}".format)
    top10["MonthlyCharges"]   = top10["MonthlyCharges"].map("${:.0f}".format)
    top10["AnnualValue"]      = top10["AnnualValue"].map("${:.0f}".format)
    top10["tenure"]           = top10["tenure"].map("{} mo".format)
    top10.columns = ["Customer ID", "Risk Score", "Risk Level",
                     "Monthly", "Annual Value", "Contract", "Tenure"]
    st.dataframe(top10, hide_index=True, use_container_width=True)

    # Scatter
    st.markdown("#### Risk score vs. monthly charges")
    scatter = preds.copy()
    scatter["Risk Category"] = scatter["ChurnProbability"].apply(
        lambda x: "High risk" if x >= 0.70 else ("Medium risk" if x >= 0.40 else "Low risk")
    )
    fig = px.scatter(
        scatter, x="MonthlyCharges", y="ChurnProbability",
        color="Risk Category",
        color_discrete_map={"High risk": "#C0392B", "Medium risk": "#E67E22", "Low risk": "#1E8449"},
        opacity=0.55,
        hover_data={"customerID": True, "Contract": True, "tenure": True, "Risk Category": False},
        labels={"MonthlyCharges": "Monthly charges ($)", "ChurnProbability": "Churn probability"},
    )
    fig.add_hline(y=threshold, line_dash="dash", line_color="#222", line_width=1.5,
                  annotation_text=f"Threshold ({threshold:.0%})",
                  annotation_position="top right")
    fig.update_layout(
        height=420,
        xaxis={**GRID, "title": "Monthly charges ($)"},
        yaxis={**GRID, "title": "Churn probability", "tickformat": ".0%"},
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        **PB,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Full table
    st.markdown(f"#### All at-risk customers ({len(at_risk):,})")
    disp = at_risk[[
        "customerID", "ChurnProbability", "RiskLevel",
        "MonthlyCharges", "AnnualValue", "Contract", "tenure",
    ]].copy()
    disp["ChurnProbability"] = disp["ChurnProbability"].map("{:.1%}".format)
    disp["MonthlyCharges"]   = disp["MonthlyCharges"].map("${:.0f}".format)
    disp["AnnualValue"]      = disp["AnnualValue"].map("${:.0f}".format)
    disp.columns = ["Customer ID", "Risk Score", "Risk Level",
                    "Monthly", "Annual Value", "Contract", "Tenure (mo)"]
    st.dataframe(disp, hide_index=True, use_container_width=True, height=380)


# ════════════════════════════════════════════════════════════════
# PAGE 3 — BUSINESS IMPACT
# ════════════════════════════════════════════════════════════════
elif page == "💰 Business Impact":
    st.markdown('<div class="ph">💰 Business Impact Analysis</div>', unsafe_allow_html=True)
    st.markdown("Quantify the financial exposure and simulate retention ROI.")
    st.divider()

    threshold = st.slider("Risk threshold", 0.30, 0.90, 0.50, 0.05)
    biz       = compute_business_impact(preds, threshold)
    safe_rev  = biz["total_annual_revenue"] - biz["revenue_at_risk"]

    # KPIs
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(kpi("Total annual revenue",  f"${biz['total_annual_revenue']:,.0f}",
                    f"{biz['total_customers']:,} customers"),
                unsafe_allow_html=True)
    c2.markdown(kpi("Revenue at risk",       f"${biz['revenue_at_risk']:,.0f}",
                    f"{biz['pct_revenue_at_risk']:.1f}% exposed", "red"),
                unsafe_allow_html=True)
    c3.markdown(kpi("Customers at risk",     f"{biz['n_at_risk']:,}",
                    f"{biz['pct_at_risk']:.1f}% of base", "orange"),
                unsafe_allow_html=True)
    c4.markdown(kpi("Avg monthly (at-risk)", f"${biz['avg_monthly_at_risk']:.0f}",
                    "Per at-risk customer / month", "green"),
                unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Waterfall + Donut
    cl, cr = st.columns([3, 2])
    with cl:
        st.markdown("#### Revenue breakdown")
        fig = go.Figure(go.Waterfall(
            orientation="v", measure=["absolute", "relative", "total"],
            x=["Total annual revenue", "Revenue at risk", "Safe revenue"],
            y=[biz["total_annual_revenue"], -biz["revenue_at_risk"], 0],
            connector={"line": {"color": "#CCC", "dash": "dot"}},
            decreasing={"marker": {"color": "#C0392B"}},
            totals={"marker":   {"color": "#2E86C1"}},
            text=[f"${biz['total_annual_revenue']:,.0f}",
                  f"-${biz['revenue_at_risk']:,.0f}",
                  f"${safe_rev:,.0f}"],
            textposition="outside",
        ))
        fig.update_layout(height=340, showlegend=False,
                          yaxis={**GRID, "tickprefix": "$", "tickformat": ",.0f"}, **PB)
        st.plotly_chart(fig, use_container_width=True)

    with cr:
        st.markdown("#### Revenue composition")
        fig = go.Figure(go.Pie(
            labels=["Safe revenue", "Revenue at risk"],
            values=[safe_rev, biz["revenue_at_risk"]],
            hole=0.62,
            marker_colors=["#1E8449", "#C0392B"],
            textinfo="percent+label", textfont_size=12,
            hovertemplate="%{label}: $%{value:,.0f}<extra></extra>",
        ))
        fig.update_layout(height=340, showlegend=False, **PB)
        st.plotly_chart(fig, use_container_width=True)

    # Retention simulator
    st.markdown("#### 💡 Retention scenario simulator")
    ret = st.slider("Estimated retention rate", 5, 40, 15, 5, format="%d%%",
                    help="What % of at-risk customers could a campaign save?")

    rev_saved   = biz["revenue_at_risk"] * ret / 100
    cust_saved  = int(biz["n_at_risk"] * ret / 100)

    c1, c2, c3 = st.columns(3)
    c1.metric("Revenue potentially saved", f"${rev_saved:,.0f}",    f"{ret}% retention rate")
    c2.metric("Customers retained",        f"~{cust_saved:,}",      f"of {biz['n_at_risk']:,} at-risk")
    c3.metric("Monthly impact",            f"${rev_saved/12:,.0f}", "per month")

    st.markdown("<br>", unsafe_allow_html=True)
    sc = retention_scenarios(biz["revenue_at_risk"])
    fig = px.bar(
        sc, x="Retention Rate", y="Revenue Saved",
        color="Revenue Saved",
        color_continuous_scale=[[0, "#AED6F1"], [1, "#1E8449"]],
        text=sc["Revenue Saved"].map("${:,.0f}".format),
        labels={"Revenue Saved": "Revenue saved ($)"},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(height=310, coloraxis_showscale=False,
                      yaxis={**GRID, "tickprefix": "$", "tickformat": ",.0f"}, **PB)
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("📋 Full scenario table"):
        sc_disp = sc.copy()
        sc_disp["Revenue Saved"]  = sc_disp["Revenue Saved"].map("${:,.0f}".format)
        sc_disp["Monthly Impact"] = sc_disp["Monthly Impact"].map("${:,.0f}".format)
        st.dataframe(sc_disp, hide_index=True, use_container_width=True)

    # Model comparison
    st.markdown("#### 📊 Model comparison")
    mc = pd.DataFrame(mets).T.reset_index()
    mc.columns = ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    melted = mc.melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig = px.bar(
        melted, x="Metric", y="Score", color="Model", barmode="group",
        color_discrete_sequence=["#AED6F1", "#2E86C1", "#1B4F72"],
        text=melted["Score"].map("{:.3f}".format),
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        height=360,
        yaxis={**GRID, "range": [0, 1.12], "title": "Score"},
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        **PB,
    )
    st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════════════
# PAGE 4 — CUSTOMER DEEP DIVE
# ════════════════════════════════════════════════════════════════
elif page == "🔍 Customer Deep Dive":
    st.markdown('<div class="ph">🔍 Customer Deep Dive</div>', unsafe_allow_html=True)
    st.markdown("Understand **why** a specific customer is flagged — powered by SHAP explainability.")
    st.divider()

    # Customer selector (sorted by risk for convenience)
    sorted_ids = preds.sort_values("ChurnProbability", ascending=False)["customerID"].tolist()
    cid = st.selectbox("Select a customer (sorted by risk — highest first)", sorted_ids)

    row   = preds[preds["customerID"] == cid].iloc[0]
    proba = row["ChurnProbability"]
    orig  = int(row["OriginalIndex"])

    # Risk badge
    if proba >= 0.70:
        color, label = "#C0392B", "HIGH RISK"
    elif proba >= 0.40:
        color, label = "#E67E22", "MEDIUM RISK"
    else:
        color, label = "#1E8449", "LOW RISK"

    _, badge_col = st.columns([2, 3])
    with badge_col:
        st.markdown(f"""
        <div style="background:{color}18;border-left:5px solid {color};
                    padding:16px 20px;border-radius:10px;">
            <div style="font-size:.7rem;color:{color};font-weight:700;
                        text-transform:uppercase;letter-spacing:.12em;">{label}</div>
            <div style="font-size:2.3rem;font-weight:800;color:{color};margin:4px 0;">
                {proba:.1%}
            </div>
            <div style="font-size:.82rem;color:#555;">
                Predicted churn probability for <b>{cid}</b>
            </div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Customer profile
    st.markdown("#### Customer profile")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Monthly charges", f"${row['MonthlyCharges']:.0f}")
    c2.metric("Annual value",    f"${row['AnnualValue']:.0f}")
    c3.metric("Tenure",          f"{row['tenure']} months")
    c4.metric("Contract",        row["Contract"])
    c5.metric("Actual churn",    "✅ Yes" if row["ChurnActual"] == 1 else "❌ No")

    st.markdown("<br>", unsafe_allow_html=True)

    # SHAP explanation
    st.markdown("#### 🧠 Why is this customer at risk?")
    st.caption("SHAP values show how each feature pushes the prediction above or below the average churn rate.")

    X_cust  = X_all.iloc[[orig]]
    sv      = explainer.shap_values(X_cust)
    if isinstance(sv, list):
        sv = sv[1]          # binary clf → take positive class
    sv_1d   = sv[0]         # shape: (n_features,)

    shap_s  = pd.Series(sv_1d, index=feat_names)
    top14   = shap_s.reindex(shap_s.abs().sort_values(ascending=False).head(14).index)
    top14   = top14.sort_values()                   # smallest at top → biggest at bottom

    bar_col = ["#C0392B" if v > 0 else "#1E8449" for v in top14.values]
    labels  = [f.replace("_", " ") for f in top14.index]

    fig = go.Figure(go.Bar(
        x=top14.values, y=labels, orientation="h",
        marker_color=bar_col,
        text=[f"{v:+.3f}" for v in top14.values],
        textposition="outside",
        hovertemplate="%{y}: %{x:+.3f}<extra></extra>",
    ))
    fig.add_vline(x=0, line_color="#333", line_width=1)
    fig.update_layout(
        height=460,
        title_text=f"Feature contributions — {cid}",
        xaxis={**GRID, "title": "SHAP value  ( + → increases churn risk )"},
        yaxis={"title": "", "autorange": "reversed"},
        **PB,
    )
    st.plotly_chart(fig, use_container_width=True)
    st.info("🔴 Red = feature **increases** churn risk   |   🟢 Green = feature **reduces** churn risk")

    # Recommended actions
    st.markdown("#### 💡 Recommended retention actions")

    ACTIONS = {
        "Contract": (
            "📋 Offer a 1-year contract upgrade",
            "Month-to-month customers are ~3× more likely to churn. A loyalty discount tied "
            "to a 12-month contract commitment is the single highest-impact retention lever.",
        ),
        "tenure": (
            "🎁 Launch a loyalty milestone reward",
            "Short tenure = low switching cost. A reward at the 3-, 6-, or 12-month mark "
            "builds emotional loyalty before the customer starts comparing competitors.",
        ),
        "MonthlyCharges": (
            "💳 Offer a personalised bundle or discount",
            "High perceived cost is a churn driver. A tailored offer — e.g. a service bundle "
            "at a net lower price — can restore perceived value and reduce price sensitivity.",
        ),
        "InternetService": (
            "🌐 Proactively verify service satisfaction",
            "Internet service quality issues are a leading predictor. A proactive check-in "
            "call or an SLA guarantee offer can pre-empt churn before the customer complains.",
        ),
        "TechSupport": (
            "🛠️ Offer a complimentary tech support session",
            "Customers without tech support churn more. Reaching out with a free onboarding "
            "or support check-in session significantly improves satisfaction and NPS.",
        ),
        "OnlineSecurity": (
            "🔒 Offer a free security add-on trial",
            "Security service adoption reduces churn. A 30-day free trial with an opt-out "
            "reminder converts passive users into sticky, higher-value subscribers.",
        ),
        "PaymentMethod": (
            "💳 Incentivise automatic payment setup",
            "Manual payment methods correlate with higher churn. A small discount for "
            "auto-pay enrolment reduces friction and stabilises revenue predictability.",
        ),
        "PaperlessBilling": (
            "📧 Simplify the billing experience",
            "Billing friction can silently drive churn. Ensure statements are clear, "
            "on-time, and offer flexible payment date options.",
        ),
    }

    top3 = shap_s.nlargest(3)
    shown = 0
    for feat in top3.index:
        key = next((k for k in ACTIONS if k.lower() in feat.lower()), None)
        if key:
            title, desc = ACTIONS[key]
        else:
            title = f"🎯 Address '{feat.replace('_', ' ')}' risk factor"
            desc  = ("This feature is contributing significantly to this customer's "
                     "churn risk. Consider a tailored outreach based on this signal.")

        st.markdown(f"""
        <div style="background:#F8FAFC;border:1px solid #E2E8F0;
                    border-left:4px solid {color};border-radius:10px;
                    padding:16px 20px;margin-bottom:10px;">
            <div style="font-size:1rem;font-weight:600;color:#1A202C;margin-bottom:5px;">
                {title}
            </div>
            <div style="font-size:.85rem;color:#4A5568;line-height:1.55;">{desc}</div>
        </div>""", unsafe_allow_html=True)
        shown += 1
        if shown >= 3:
            break