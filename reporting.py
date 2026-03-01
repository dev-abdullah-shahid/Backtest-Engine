# reporting.py
# Responsibility: Generate a professional PDF performance report
# combining backtest and forward analysis.
#
# Uses ReportLab for PDF layout and Kaleido (via Plotly) for chart images.
# The PDF is returned as bytes so Streamlit can serve it as a download.

import io
import tempfile
import os
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, Image, KeepTogether
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT

from drawdown import compute_drawdown


# ─────────────────────────────────────────────────────────────────────────────
# COLOUR PALETTE (matches the Streamlit UI for consistency)
# ─────────────────────────────────────────────────────────────────────────────
BLUE   = colors.HexColor("#2196F3")
GREEN  = colors.HexColor("#26a69a")
RED    = colors.HexColor("#ef5350")
ORANGE = colors.HexColor("#ffa726")
DARK   = colors.HexColor("#1a1a2e")
LIGHT  = colors.HexColor("#f8f9fa")
GREY   = colors.HexColor("#888888")
WHITE  = colors.white


def _chart_to_image(fig: go.Figure, width: int = 700, height: int = 300) -> str:
    """
    Renders a Plotly figure to a temporary PNG file.
    Returns the file path. ReportLab reads the image from disk.
    Requires kaleido: pip install kaleido
    """
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    fig.write_image(tmp.name, width=width, height=height, scale=2)
    return tmp.name


def _build_balance_chart(
    backtest_df: pd.DataFrame,
    forward_df: pd.DataFrame
) -> go.Figure:
    """Builds a side-by-side balance curve chart for the PDF."""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=backtest_df["close_time"],
        y=backtest_df["balance"],
        name="Backtest",
        line=dict(color="#2196F3", width=2),
        fill="tozeroy",
        fillcolor="rgba(33,150,243,0.08)",
    ))

    fig.add_trace(go.Scatter(
        x=forward_df["close_time"],
        y=forward_df["balance"],
        name="Forward",
        line=dict(color="#26a69a", width=2),
        fill="tozeroy",
        fillcolor="rgba(38,166,154,0.08)",
    ))

    fig.update_layout(
        title="Balance Curve — Backtest vs Forward",
        plot_bgcolor="white", paper_bgcolor="white",
        height=300, margin=dict(l=40, r=20, t=40, b=40),
        legend=dict(orientation="h", y=1.1),
        font=dict(size=11),
    )
    return fig


def _build_drawdown_chart(
    backtest_df: pd.DataFrame,
    forward_df: pd.DataFrame
) -> go.Figure:
    """Builds overlaid drawdown chart for both datasets."""
    fig = go.Figure()

    bt_dd = compute_drawdown(backtest_df["balance"])
    fw_dd = compute_drawdown(forward_df["balance"])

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
        plot_bgcolor="white", paper_bgcolor="white",
        height=260, margin=dict(l=40, r=20, t=40, b=40),
        legend=dict(orientation="h", y=1.1),
        font=dict(size=11),
    )
    return fig


def generate_pdf_report(
    backtest_df: pd.DataFrame,
    forward_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    score_result: dict,
    sub_scores_table: list[dict],
    bt_metrics: dict,
    fw_metrics: dict,
    warnings: list[dict],
) -> bytes:
    """
    Master PDF generation function.
    Returns the PDF as bytes for Streamlit's st.download_button().

    Structure:
        Page 1: Header + Summary metrics (both datasets)
        Page 2: Comparison table + Robustness score
        Page 3: Charts (balance + drawdown)
        Page 4: Interpretation + warnings
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=2*cm, leftMargin=2*cm,
        topMargin=2*cm, bottomMargin=2*cm,
        title="MT5 Strategy Performance Report",
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=22, textColor=DARK,
        spaceAfter=6, alignment=TA_CENTER,
    )
    h2_style = ParagraphStyle(
        "H2", parent=styles["Heading2"],
        fontSize=13, textColor=DARK,
        spaceBefore=16, spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "Body", parent=styles["Normal"],
        fontSize=10, textColor=colors.HexColor("#333333"),
        spaceAfter=4, leading=15,
    )
    caption_style = ParagraphStyle(
        "Caption", parent=styles["Normal"],
        fontSize=8, textColor=GREY,
        alignment=TA_CENTER, spaceAfter=8,
    )
    warning_style = ParagraphStyle(
        "Warning", parent=styles["Normal"],
        fontSize=10, textColor=colors.HexColor("#b71c1c"),
        spaceAfter=4, leading=15,
    )

    story = []

    # ── HEADER ────────────────────────────────────────────────────────────────
    story.append(Paragraph("MT5 Strategy Performance Report", title_style))
    story.append(Paragraph(
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        caption_style
    ))
    story.append(HRFlowable(width="100%", thickness=2, color=BLUE, spaceAfter=16))

    # ── SECTION 1: SUMMARY METRICS ────────────────────────────────────────────
    story.append(Paragraph("1. Performance Summary", h2_style))

    summary_data = [
        ["Metric", "Backtest", "Forward"],
        ["Net Profit ($)",
         f"${bt_metrics['net_profit']:,.2f}",
         f"${fw_metrics['net_profit']:,.2f}"],
        ["Net Profit (%)",
         f"{bt_metrics['net_profit_pct']}%",
         f"{fw_metrics['net_profit_pct']}%"],
        ["Total Trades",
         str(bt_metrics['total_trades']),
         str(fw_metrics['total_trades'])],
        ["Win Rate",
         f"{bt_metrics['win_rate']}%",
         f"{fw_metrics['win_rate']}%"],
        ["Profit Factor",
         str(bt_metrics['profit_factor']),
         str(fw_metrics['profit_factor'])],
        ["Expectancy ($)",
         f"${bt_metrics['expectancy']:,.2f}",
         f"${fw_metrics['expectancy']:,.2f}"],
        ["Avg Win ($)",
         f"${bt_metrics['avg_win']:,.2f}",
         f"${fw_metrics['avg_win']:,.2f}"],
        ["Avg Loss ($)",
         f"${bt_metrics['avg_loss']:,.2f}",
         f"${fw_metrics['avg_loss']:,.2f}"],
        ["Max Drawdown",
         f"{bt_metrics['max_drawdown_pct']:.2f}%",
         f"{fw_metrics['max_drawdown_pct']:.2f}%"],
        ["Calmar Ratio",
         str(bt_metrics['calmar_ratio']),
         str(fw_metrics['calmar_ratio'])],
    ]

    summary_table = Table(summary_data, colWidths=[7*cm, 5*cm, 5*cm])
    summary_table.setStyle(TableStyle([
        ("BACKGROUND",   (0, 0), (-1, 0), BLUE),
        ("TEXTCOLOR",    (0, 0), (-1, 0), WHITE),
        ("FONTNAME",     (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",     (0, 0), (-1, 0), 11),
        ("ALIGN",        (0, 0), (-1, -1), "CENTER"),
        ("FONTSIZE",     (0, 1), (-1, -1), 10),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [LIGHT, WHITE]),
        ("GRID",         (0, 0), (-1, -1), 0.5, colors.HexColor("#dddddd")),
        ("TOPPADDING",   (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 0.5*cm))

    # ── SECTION 2: COMPARISON TABLE ───────────────────────────────────────────
    story.append(Paragraph("2. Backtest vs Forward Comparison", h2_style))
    story.append(Paragraph(
        "Deviation = ((Forward − Backtest) / |Backtest|) × 100. "
        "Flagged metrics have exceeded the defined deviation thresholds.",
        body_style
    ))

    comp_data = [["Metric", "Backtest", "Forward", "Deviation %", "Status"]]
    for _, row in comparison_df.iterrows():
        status = "🚨 FLAG" if row["Flagged"] else "✓"
        flag_color = colors.HexColor("#ffebee") if row["Flagged"] else WHITE
        comp_data.append([
            row["Metric"],
            f"{row['Backtest']:.2f}",
            f"{row['Forward']:.2f}",
            f"{row['Deviation (%)']:+.1f}%",
            status,
        ])

    comp_table = Table(comp_data, colWidths=[5.5*cm, 3.5*cm, 3.5*cm, 3*cm, 2*cm])
    ts = [
        ("BACKGROUND",    (0, 0), (-1, 0), DARK),
        ("TEXTCOLOR",     (0, 0), (-1, 0), WHITE),
        ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, -1), 9),
        ("ALIGN",         (1, 0), (-1, -1), "CENTER"),
        ("GRID",          (0, 0), (-1, -1), 0.4, colors.HexColor("#dddddd")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [LIGHT, WHITE]),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]
    # Highlight flagged rows
    for i, (_, row) in enumerate(comparison_df.iterrows(), start=1):
        if row["Flagged"]:
            ts.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#fff3e0")))
            ts.append(("TEXTCOLOR", (4, i), (4, i), colors.HexColor("#b71c1c")))
    comp_table.setStyle(TableStyle(ts))
    story.append(comp_table)
    story.append(Spacer(1, 0.5*cm))

    # ── SECTION 3: ROBUSTNESS SCORE ───────────────────────────────────────────
    story.append(Paragraph("3. Robustness Score", h2_style))

    score_color_map = {
        "Strong": GREEN, "Moderate": ORANGE,
        "Weak": colors.HexColor("#ef6c00"), "Unstable": RED
    }
    sc = score_result["overall_score"]
    label = score_result["interpretation"]
    sc_color = score_color_map.get(label, GREY)

    score_display = Table(
        [[f"{sc:.1f} / 100", f"{score_result['emoji']} {label}"]],
        colWidths=[6*cm, 6*cm]
    )
    score_display.setStyle(TableStyle([
        ("FONTNAME",     (0, 0), (-1, -1), "Helvetica-Bold"),
        ("FONTSIZE",     (0, 0), (0, 0), 28),
        ("FONTSIZE",     (1, 0), (1, 0), 16),
        ("TEXTCOLOR",    (0, 0), (0, 0), sc_color),
        ("TEXTCOLOR",    (1, 0), (1, 0), sc_color),
        ("ALIGN",        (0, 0), (-1, -1), "CENTER"),
        ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",   (0, 0), (-1, -1), 12),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
        ("BOX",          (0, 0), (-1, -1), 1.5, sc_color),
        ("BACKGROUND",   (0, 0), (-1, -1), LIGHT),
    ]))
    story.append(score_display)
    story.append(Spacer(1, 0.3*cm))

    # Sub-scores breakdown table
    sub_data = [["Component", "Score", "Weight", "Weighted", "Status"]]
    for r in sub_scores_table:
        sub_data.append([
            r["Component"], str(r["Score (0–100)"]),
            r["Weight"], str(r["Weighted Score"]), r["Status"]
        ])
    sub_table = Table(sub_data, colWidths=[6.5*cm, 2.5*cm, 2*cm, 3*cm, 2*cm])
    sub_table.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0), DARK),
        ("TEXTCOLOR",     (0, 0), (-1, 0), WHITE),
        ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, -1), 9),
        ("ALIGN",         (1, 0), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [LIGHT, WHITE]),
        ("GRID",          (0, 0), (-1, -1), 0.4, colors.HexColor("#dddddd")),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(sub_table)
    story.append(Spacer(1, 0.5*cm))

    # ── SECTION 4: CHARTS ─────────────────────────────────────────────────────
    story.append(Paragraph("4. Visual Analysis", h2_style))

    chart_paths = []
    try:
        bal_fig = _build_balance_chart(backtest_df, forward_df)
        bal_path = _chart_to_image(bal_fig, width=680, height=280)
        chart_paths.append(bal_path)
        story.append(Image(bal_path, width=16*cm, height=7*cm))
        story.append(Paragraph("Balance curves — Backtest (blue) vs Forward (green)", caption_style))
        story.append(Spacer(1, 0.3*cm))

        dd_fig = _build_drawdown_chart(backtest_df, forward_df)
        dd_path = _chart_to_image(dd_fig, width=680, height=240)
        chart_paths.append(dd_path)
        story.append(Image(dd_path, width=16*cm, height=6*cm))
        story.append(Paragraph("Drawdown — Backtest (blue) vs Forward (red)", caption_style))

    except Exception as e:
        story.append(Paragraph(
            f"Note: Chart rendering requires kaleido. Install with: pip install kaleido. ({e})",
            body_style
        ))

    story.append(Spacer(1, 0.4*cm))

    # ── SECTION 5: INTERPRETATION ─────────────────────────────────────────────
    story.append(Paragraph("5. Interpretation & Warnings", h2_style))

    if warnings:
        story.append(Paragraph(
            "The following metrics have exceeded deviation thresholds between "
            "backtest and forward performance:",
            body_style
        ))
        story.append(Spacer(1, 0.2*cm))
        for w in warnings:
            clean = w["message"].replace("⚠️ **", "").replace("**", "")
            story.append(Paragraph(f"• {clean}", warning_style))
    else:
        story.append(Paragraph(
            "✅ No significant deviations detected. Forward performance is "
            "tracking within acceptable thresholds of the backtest.",
            body_style
        ))

    story.append(Spacer(1, 0.3*cm))

    interp_text = {
        "Strong":   "The strategy demonstrates strong robustness. Forward results "
                    "closely mirror backtest performance across all key dimensions. "
                    "The strategy shows genuine edge with low overfitting risk.",
        "Moderate": "The strategy shows moderate robustness. Some divergence exists "
                    "between backtest and forward results. Monitor closely and "
                    "consider reducing position size until more forward data is available.",
        "Weak":     "The strategy shows weak robustness. Significant deviation between "
                    "backtest and forward results. This may indicate overfitting or "
                    "changed market conditions. Consider pausing live trading.",
        "Unstable": "The strategy is unstable. Forward results diverge substantially "
                    "from backtest. Do NOT trade live with this strategy until the "
                    "cause of divergence is identified and resolved.",
    }

    story.append(Paragraph(
        f"Overall Assessment ({label}): {interp_text.get(label, '')}",
        body_style
    ))

    story.append(Spacer(1, 0.5*cm))
    story.append(HRFlowable(width="100%", thickness=1, color=GREY))
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph(
        "This report was generated by MT5 Backtest Analyser. "
        "Past performance does not guarantee future results.",
        caption_style
    ))

    # ── BUILD PDF ─────────────────────────────────────────────────────────────
    doc.build(story)

    # Clean up temp image files
    for path in chart_paths:
        try:
            os.unlink(path)
        except Exception:
            pass

    return buffer.getvalue()