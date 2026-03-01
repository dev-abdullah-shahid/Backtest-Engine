# app.py
# Phase 2 extension — adds:
#   - Forward CSV uploader
#   - Backtest vs Forward comparison engine
#   - Deviation warnings
#   - Robustness score dashboard
#   - PDF export button
#
# Phase 1 features are preserved in full.

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data_loader import load_mt5_csv, load_forward_csv, get_dataset_summary
from metrics import compute_all_metrics
from drawdown import compute_drawdown
from comparison import build_comparison_table, get_flagged_warnings, get_metrics_for_scoring
from scoring import compute_robustness_score, format_sub_scores_table
from reporting import generate_pdf_report


# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MT5 Backtest Analyser",
    page_icon="📈",
    layout="wide",
)


# ─────────────────────────────────────────────────────────────────────────────
# SHARED UI HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def metric_card(label, value, delta="", color="#ffffff"):
    st.markdown(
        f"""<div style="background:{color};border-radius:10px;padding:16px 20px;
        margin-bottom:10px;box-shadow:0 1px 4px rgba(0,0,0,0.12);">
        <div style="font-size:12px;color:#888;font-weight:500;margin-bottom:4px;">{label}</div>
        <div style="font-size:24px;font-weight:700;color:#111;">{value}</div>
        <div style="font-size:11px;color:#666;margin-top:2px;">{delta}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def build_equity_chart(df, title="Balance Curve"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["close_time"], y=df["balance"],
        mode="lines", name="Balance",
        line=dict(color="#2196F3", width=2),
        fill="tozeroy", fillcolor="rgba(33,150,243,0.08)",
        hovertemplate="<b>%{x}</b><br>Balance: $%{y:,.2f}<extra></extra>",
    ))
    bar_colors = ["#26a69a" if p > 0 else "#ef5350" for p in df["profit"]]
    fig.add_trace(go.Bar(
        x=df["close_time"], y=df["profit"],
        name="Trade P&L", marker_color=bar_colors,
        opacity=0.55, yaxis="y2",
        hovertemplate="<b>%{x}</b><br>P&L: $%{y:,.2f}<extra></extra>",
    ))
    fig.update_layout(
        title=title, height=400, plot_bgcolor="white", paper_bgcolor="white",
        hovermode="x unified",
        yaxis=dict(title="Balance ($)", showgrid=True, gridcolor="#f0f0f0"),
        yaxis2=dict(title="P&L ($)", overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", y=1.12),
    )
    return fig


def build_drawdown_chart(df, title="Drawdown"):
    dd = compute_drawdown(df["balance"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["close_time"], y=-dd,
        mode="lines", fill="tozeroy",
        line=dict(color="#ef5350", width=1.5),
        fillcolor="rgba(239,83,80,0.12)",
        hovertemplate="<b>%{x}</b><br>Drawdown: %{customdata:.2f}%<extra></extra>",
        customdata=dd,
    ))
    fig.update_layout(
        title=title, height=280, plot_bgcolor="white", paper_bgcolor="white",
        yaxis=dict(title="Drawdown (%)", ticksuffix="%", gridcolor="#f0f0f0"),
        showlegend=False, hovermode="x unified",
    )
    return fig


def build_profit_distribution(df):
    profits = df["profit"]
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=profits[profits > 0], name="Wins",
        marker_color="#26a69a", opacity=0.75, nbinsx=25,
    ))
    fig.add_trace(go.Histogram(
        x=profits[profits < 0], name="Losses",
        marker_color="#ef5350", opacity=0.75, nbinsx=25,
    ))
    fig.update_layout(
        barmode="overlay", title="P&L Distribution",
        height=280, plot_bgcolor="white", paper_bgcolor="white",
        legend=dict(orientation="h", y=1.12),
    )
    return fig


def render_metrics_dashboard(metrics):
    col1, col2, col3, col4 = st.columns(4)
    pf_color = "#e8f5e9" if metrics["profit_factor"] >= 1.5 else "#fff8e1" if metrics["profit_factor"] >= 1.0 else "#ffebee"
    with col1:
        metric_card("Net Profit", f"${metrics['net_profit']:,.2f}", f"{metrics['net_profit_pct']}%", "#e8f5e9" if metrics["net_profit"] > 0 else "#ffebee")
        metric_card("Profit Factor", str(metrics["profit_factor"]), "Gross win / Gross loss", pf_color)
    with col2:
        metric_card("Win Rate", f"{metrics['win_rate']}%", f"{metrics['win_count']}W / {metrics['loss_count']}L", "#e8f5e9" if metrics["win_rate"] >= 50 else "#ffebee")
        metric_card("Total Trades", str(metrics["total_trades"]), "", "#f3f4f6")
    with col3:
        metric_card("Expectancy", f"${metrics['expectancy']:,.2f}", "Expected $ per trade", "#e8f5e9" if metrics["expectancy"] > 0 else "#ffebee")
        metric_card("Max Drawdown", f"{metrics['max_drawdown_pct']:.2f}%", "Peak-to-trough", "#ffebee" if metrics["max_drawdown_pct"] > 20 else "#fff8e1")
    with col4:
        metric_card("Avg Win", f"${metrics['avg_win']:,.2f}", f"Best: ${metrics['largest_win']:,.2f}", "#e8f5e9")
        metric_card("Avg Loss", f"${metrics['avg_loss']:,.2f}", f"Worst: ${metrics['largest_loss']:,.2f}", "#ffebee")


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 2 — COMPARISON UI HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def build_overlay_chart(backtest_df, forward_df):
    """Overlays both balance curves on one chart for direct visual comparison."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=backtest_df["close_time"], y=backtest_df["balance"],
        name="Backtest", line=dict(color="#2196F3", width=2),
        hovertemplate="Backtest: $%{y:,.2f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=forward_df["close_time"], y=forward_df["balance"],
        name="Forward", line=dict(color="#26a69a", width=2),
        hovertemplate="Forward: $%{y:,.2f}<extra></extra>",
    ))
    fig.update_layout(
        title="Balance Curve — Backtest vs Forward",
        height=380, plot_bgcolor="white", paper_bgcolor="white",
        legend=dict(orientation="h", y=1.12), hovermode="x unified",
        yaxis=dict(title="Balance ($)", gridcolor="#f0f0f0"),
    )
    return fig


def build_overlay_drawdown(backtest_df, forward_df):
    bt_dd = compute_drawdown(backtest_df["balance"])
    fw_dd = compute_drawdown(forward_df["balance"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=backtest_df["close_time"], y=-bt_dd,
        name="Backtest DD", fill="tozeroy",
        line=dict(color="#2196F3", width=1.5),
        fillcolor="rgba(33,150,243,0.10)",
    ))
    fig.add_trace(go.Scatter(
        x=forward_df["close_time"], y=-fw_dd,
        name="Forward DD", fill="tozeroy",
        line=dict(color="#ef5350", width=1.5),
        fillcolor="rgba(239,83,80,0.10)",
    ))
    fig.update_layout(
        title="Drawdown Comparison",
        height=300, plot_bgcolor="white", paper_bgcolor="white",
        legend=dict(orientation="h", y=1.12), hovermode="x unified",
        yaxis=dict(title="Drawdown (%)", ticksuffix="%", gridcolor="#f0f0f0"),
    )
    return fig


def render_comparison_table(comparison_df):
    """
    Renders the comparison DataFrame with colour-coded deviation
    and flag indicators directly in Streamlit.
    """
    def color_deviation(val):
        if isinstance(val, float):
            if abs(val) > 30:
                return "color: #ef5350; font-weight: 700"
            elif abs(val) > 15:
                return "color: #ffa726; font-weight: 600"
            else:
                return "color: #26a69a"
        return ""

    def flag_icon(val):
        return "🚨" if val else "✓"

    display_df = comparison_df.copy()
    display_df["Flagged"] = display_df["Flagged"].apply(flag_icon)
    display_df = display_df.drop(columns=["Higher_is_Better"])

    st.dataframe(
        display_df.style.applymap(color_deviation, subset=["Deviation (%)"]),
        use_container_width=True,
        hide_index=True,
    )


def render_robustness_score(score_result, sub_scores_table):
    """Renders the robustness score gauge and sub-score breakdown."""
    score = score_result["overall_score"]
    color = score_result["color"]
    label = score_result["interpretation"]
    emoji = score_result["emoji"]

    # Score gauge using Plotly
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        title={"text": f"{emoji} {label}", "font": {"size": 18}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": color, "thickness": 0.25},
            "steps": [
                {"range": [0,  40], "color": "#ffebee"},
                {"range": [40, 60], "color": "#fff3e0"},
                {"range": [60, 80], "color": "#fff8e1"},
                {"range": [80, 100], "color": "#e8f5e9"},
            ],
            "threshold": {
                "line": {"color": color, "width": 4},
                "thickness": 0.8, "value": score,
            },
        },
        number={"suffix": " / 100", "font": {"size": 28, "color": color}},
    ))
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20),
                      paper_bgcolor="white")
    st.plotly_chart(fig, use_container_width=True)

    # Sub-score breakdown
    sub_df = pd.DataFrame(sub_scores_table)
    st.dataframe(sub_df, use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────────────────────────────────────
def main():

    st.title("📈 MT5 Backtest Analyser — Phase 2")
    st.markdown(
        "Upload a **backtest CSV** to analyse performance, or add a "
        "**forward CSV** to run the comparison engine and generate a PDF report."
    )
    st.markdown("---")

    # ── SIDEBAR ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Configuration")

        st.subheader("📁 Backtest File")
        bt_file = st.file_uploader(
            "Upload MT5 Backtest CSV", type=["csv", "txt"], key="bt_upload"
        )

        st.markdown("---")
        st.subheader("📁 Forward / Demo File")
        fw_file = st.file_uploader(
            "Upload Forward Trade CSV", type=["csv", "txt"], key="fw_upload",
            help="Export from your demo account trade history in the same MT5 format."
        )

        st.markdown("---")
        starting_balance_override = st.number_input(
            "Starting Balance Override ($)",
            min_value=0.0, value=0.0, step=100.0,
            help="Set if balance column is missing. Applies to both files."
        )

        st.markdown("---")
        st.markdown("**Deviation Thresholds**")
        st.caption(
            "These control when a metric is flagged as a significant deviation."
        )
        exp_thresh = st.slider("Expectancy threshold (%)", 10, 60, 30)
        pf_thresh  = st.slider("Profit Factor threshold (%)", 10, 50, 25)
        dd_thresh  = st.slider("Drawdown threshold (%)", 20, 80, 40)
        freq_thresh = st.slider("Frequency threshold (%)", 10, 60, 30)

    # ── NO FILES ──────────────────────────────────────────────────────────────
    if bt_file is None:
        st.info("👈 Upload a backtest CSV from the sidebar to begin.")
        return

    # ── LOAD BACKTEST ─────────────────────────────────────────────────────────
    with st.spinner("Parsing backtest..."):
        try:
            backtest_df = load_mt5_csv(bt_file)
        except ValueError as e:
            st.error(f"❌ Backtest parse error: {e}")
            st.stop()

    if starting_balance_override > 0:
        backtest_df["balance"] = (
            starting_balance_override + backtest_df["profit"].cumsum()
        )

    bt_metrics = compute_all_metrics(backtest_df)

    # ── TAB LAYOUT ────────────────────────────────────────────────────────────
    # Tab 1 = single backtest analysis (Phase 1, preserved)
    # Tab 2 = comparison engine (Phase 2)
    if fw_file is not None:
        tab1, tab2 = st.tabs(["📊 Backtest Analysis", "⚡ Comparison Engine"])
    else:
        tab1, = st.tabs(["📊 Backtest Analysis"])

    # ── TAB 1: PHASE 1 ANALYSIS ───────────────────────────────────────────────
    with tab1:
        st.success(f"✅ Backtest loaded — {len(backtest_df):,} trades")
        st.subheader("📊 Performance Metrics")
        render_metrics_dashboard(bt_metrics)

        st.markdown("---")
        st.subheader("📈 Balance Curve")
        st.plotly_chart(build_equity_chart(backtest_df), use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📉 Drawdown")
            st.plotly_chart(build_drawdown_chart(backtest_df), use_container_width=True)
        with col2:
            st.subheader("🎯 P&L Distribution")
            st.plotly_chart(build_profit_distribution(backtest_df), use_container_width=True)

        with st.expander("📋 Raw Trade Data"):
            st.dataframe(backtest_df, use_container_width=True, height=350)

        with st.expander("📐 Extended Metrics"):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**Calmar Ratio:** `{bt_metrics['calmar_ratio']}`")
                st.markdown(f"**Gross Profit:** `${bt_metrics['gross_profit']:,.2f}`")
                st.markdown(f"**Gross Loss:** `${bt_metrics['gross_loss']:,.2f}`")
            with c2:
                st.markdown(f"**Starting Balance:** `${bt_metrics['starting_balance']:,.2f}`")
                wl = abs(bt_metrics['avg_win'] / bt_metrics['avg_loss']) if bt_metrics['avg_loss'] != 0 else 0
                st.markdown(f"**Win/Loss Ratio:** `{wl:.2f}`")
                st.markdown(f"**Loss Rate:** `{100 - bt_metrics['win_rate']:.1f}%`")

    # ── TAB 2: PHASE 2 COMPARISON ─────────────────────────────────────────────
    if fw_file is not None:
        with tab2:

            with st.spinner("Parsing forward data..."):
                try:
                    forward_df = load_forward_csv(fw_file)
                except ValueError as e:
                    st.error(f"❌ Forward parse error: {e}")
                    st.stop()

            if starting_balance_override > 0:
                forward_df["balance"] = (
                    starting_balance_override + forward_df["profit"].cumsum()
                )

            fw_metrics = compute_all_metrics(forward_df)

            st.success(
                f"✅ Forward loaded — {len(forward_df):,} trades | "
                f"Backtest: {len(backtest_df):,} trades"
            )

            # ── Dataset info cards ────────────────────────────────────────────
            bt_summary = get_dataset_summary(backtest_df, "Backtest")
            fw_summary = get_dataset_summary(forward_df, "Forward")

            info_col1, info_col2 = st.columns(2)
            with info_col1:
                st.markdown(
                    f"**🔵 Backtest** | {bt_summary['date_from']} → {bt_summary['date_to']} "
                    f"| {bt_summary['trades']} trades | "
                    f"Start: ${bt_summary['starting_balance']:,.0f} → "
                    f"End: ${bt_summary['ending_balance']:,.0f}"
                )
            with info_col2:
                st.markdown(
                    f"**🟢 Forward** | {fw_summary['date_from']} → {fw_summary['date_to']} "
                    f"| {fw_summary['trades']} trades | "
                    f"Start: ${fw_summary['starting_balance']:,.0f} → "
                    f"End: ${fw_summary['ending_balance']:,.0f}"
                )

            st.markdown("---")

            # ── Overlay charts ────────────────────────────────────────────────
            st.subheader("📈 Visual Comparison")
            st.plotly_chart(
                build_overlay_chart(backtest_df, forward_df),
                use_container_width=True
            )
            st.plotly_chart(
                build_overlay_drawdown(backtest_df, forward_df),
                use_container_width=True
            )

            st.markdown("---")

            # ── Comparison table ──────────────────────────────────────────────
            st.subheader("📊 Metric Comparison Table")
            st.caption(
                "Deviation = ((Forward − Backtest) / |Backtest|) × 100  |  "
                "🚨 = threshold exceeded"
            )

            comparison_df = build_comparison_table(backtest_df, forward_df)
            render_comparison_table(comparison_df)

            # ── Warnings ──────────────────────────────────────────────────────
            warnings = get_flagged_warnings(comparison_df)
            if warnings:
                st.markdown("---")
                st.subheader("⚠️ Deviation Alerts")
                for w in warnings:
                    st.warning(w["message"])
            else:
                st.success(
                    "✅ No significant deviations detected — "
                    "forward results are tracking within acceptable thresholds."
                )

            st.markdown("---")

            # ── Robustness Score ──────────────────────────────────────────────
            st.subheader("🏆 Robustness Score")
            score_metrics = get_metrics_for_scoring(backtest_df, forward_df)
            score_result = compute_robustness_score(score_metrics)
            sub_scores_table = format_sub_scores_table(score_result)

            score_col, breakdown_col = st.columns([1, 1.6])
            with score_col:
                render_robustness_score(score_result, sub_scores_table)
            with breakdown_col:
                st.markdown("**Score Interpretation:**")
                st.markdown("""
                | Range | Label | Meaning |
                |-------|-------|---------|
                | 80–100 | ✅ Strong | Forward closely mirrors backtest |
                | 60–79 | ⚡ Moderate | Minor drift — monitor closely |
                | 40–59 | ⚠️ Weak | Notable divergence — reduce size |
                | 0–39 | 🚨 Unstable | Do not trade live |
                """)

            st.markdown("---")

            # ── PDF Export ────────────────────────────────────────────────────
            st.subheader("📄 Generate Report")
            st.markdown(
                "Click below to generate a professional PDF report "
                "containing all metrics, charts, and the robustness score."
            )

            if st.button("🖨️ Generate PDF Report", type="primary"):
                with st.spinner("Building PDF... (this may take 10–20 seconds for chart rendering)"):
                    try:
                        pdf_bytes = generate_pdf_report(
                            backtest_df=backtest_df,
                            forward_df=forward_df,
                            comparison_df=comparison_df,
                            score_result=score_result,
                            sub_scores_table=sub_scores_table,
                            bt_metrics=bt_metrics,
                            fw_metrics=fw_metrics,
                            warnings=warnings,
                        )
                        st.download_button(
                            label="📥 Download PDF Report",
                            data=pdf_bytes,
                            file_name=f"mt5_report_{pd.Timestamp.now().strftime('%Y%m%d_%H%M')}.pdf",
                            mime="application/pdf",
                        )
                        st.success("✅ PDF ready — click the download button above.")
                    except Exception as e:
                        st.error(f"PDF generation failed: {e}")
                        st.info("Make sure kaleido is installed: `pip install kaleido`")


if __name__ == "__main__":
    main()