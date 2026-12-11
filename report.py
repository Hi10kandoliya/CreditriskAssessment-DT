"""Builds the SHAP chart and the PDF credit decision report for loan officers."""
from __future__ import annotations

import io
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from credit_model import FEATURE_LABELS

DECISION_COLORS = {"APPROVE": "#1b8a3b", "MANUAL REVIEW": "#d98200", "DECLINE": "#c62828"}


def contribution_figure(contrib, top: int = 8):
    """Horizontal bar chart of SHAP contributions (red raises risk, green lowers it)."""
    s = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:top][::-1]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh([FEATURE_LABELS[f] for f in s.index], s.values,
            color=["#c62828" if v > 0 else "#1b8a3b" for v in s.values])
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("Impact on default risk (SHAP, log-odds)  |  red = raises risk, green = lowers risk")
    ax.xaxis.label.set_size(8)
    fig.tight_layout()
    return fig


def _bullets(items, style, empty="None identified"):
    items = items or [empty]
    return [Paragraph("&bull; " + escape(t), style) for t in items]


def build_pdf(a: dict) -> bytes:
    app = a["applicant"]
    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["BodyText"], fontSize=9.5, leading=13)
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=10, textColor=colors.grey)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=4)
    dec_color = colors.HexColor(DECISION_COLORS[a["decision"]])

    cell = ParagraphStyle("cell", parent=body, fontSize=9, leading=11)

    def table(rows, widths=(6 * cm, 11 * cm)):
        rows = [[Paragraph(escape(str(c)), cell) for c in r] for r in rows]
        t = Table(rows, colWidths=widths)
        t.setStyle(TableStyle([
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f3f4f6")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        return t

    story = [
        Paragraph("Credit Decision Support Report", ss["Title"]),
        Paragraph(f"Application ID: {app['application_id']} &nbsp;|&nbsp; "
                  f"Generated: {app['submitted_at']}", small),
        Spacer(1, 8),
    ]

    # 1. Recommendation
    box = Table([[Paragraph(f"<b>Recommendation: {a['decision']}</b>",
                            ParagraphStyle("d", parent=body, fontSize=14, textColor=colors.white,
                                           leading=18)),
                  Paragraph(f"Score <b>{a['score']}</b> &nbsp; PD <b>{a['prob']:.1%}</b>",
                            ParagraphStyle("s", parent=body, fontSize=12, textColor=colors.white,
                                           leading=16, alignment=2))]],
                colWidths=[9.5 * cm, 7.5 * cm])
    box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), dec_color),
                             ("TOPPADDING", (0, 0), (-1, -1), 8),
                             ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    p = a["policy"]
    story += [box, Spacer(1, 4), Paragraph(
        f"Decision rules: PD below {p['approve_cut']:.0%} = approve; "
        f"{p['approve_cut']:.0%} to {p['decline_cut']:.0%} = manual review; "
        f"{p['decline_cut']:.0%} or above = decline. Any policy referral trigger moves an "
        f"approvable file to manual review.", small)]

    # 2. Applicant summary
    story.append(Paragraph("Applicant and loan summary", h2))
    story.append(table([
        ["Applicant", app.get("name") or "Not provided"],
        ["Annual income", f"${app['annual_income']:,.0f}"],
        ["Monthly debt payments", f"${app['monthly_debt_payments']:,.0f}"],
        ["Employment", f"{app['employment_type'].replace('_', ' ')}, {app['employment_years']} yrs"],
        ["Housing", app["home_ownership"]],
        ["Requested loan", f"${app['loan_amount']:,.0f} over {app['loan_term_months']} months "
                           f"({app['loan_purpose'].replace('_', ' ')})"],
        ["Credit history", f"{app['credit_history_years']} yrs, {app['open_accounts']} open accounts, "
                           f"{app['credit_utilization']:.0%} utilization"],
        ["Delinquencies (2y) / prior default",
         f"{app['delinquencies_2y']} / {'Yes' if app['prior_default'] else 'No'}"],
    ]))

    # 3. Indicative terms
    story.append(Paragraph("Indicative terms", h2))
    t = a["terms"]
    if t:
        story.append(table([
            ["Indicative interest rate (APR)", f"{t['rate']:.2f}%  (illustrative risk-based pricing)"],
            ["Estimated monthly payment", f"${t['payment']:,.2f}"],
            ["Payment-to-income", f"{t['payment_to_income']:.1%}"],
            ["Post-loan debt-to-income", f"{t['post_dti']:.1%}"],
        ]))
    else:
        story.append(Paragraph("Not applicable: application does not meet the risk appetite.", body))

    # 4. Drivers
    story.append(Paragraph("Key factors increasing risk (basis for adverse-action reasons)", h2))
    story += _bullets(a["risk_factors"], body)
    story.append(Paragraph("Key factors reducing risk", h2))
    story += _bullets(a["protective"], body)
    story.append(Paragraph("Policy referral triggers", h2))
    story += _bullets(a["flags"], body, empty="None triggered")

    # 5. Chart
    fig = contribution_figure(a["contrib"])
    img = io.BytesIO()
    fig.savefig(img, format="png", dpi=150)
    plt.close(fig)
    img.seek(0)
    story.append(KeepTogether([Paragraph("Explanation of this score (SHAP)", h2),
                               Image(img, width=16 * cm, height=16 * cm * 3.6 / 7)]))

    # 6. Governance
    m = a["model_metrics"]
    story.append(Paragraph("Model and governance notes", h2))
    story += _bullets([
        "Model: CatBoost gradient-boosted decision trees; explanations via SHAP TreeExplainer.",
        f"Validation: AUC {m.get('auc', 'n/a')}, Gini {m.get('gini', 'n/a')}, KS {m.get('ks', 'n/a')} "
        f"(source: {m.get('data_source', 'n/a')}).",
        "Age is collected only to confirm legal eligibility and is not used in scoring.",
        "This report supports, and does not replace, a credit officer's judgement. "
        "Final decisions must follow the institution's credit policy and applicable lending laws.",
    ], small)

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                      topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                      title="Credit Decision Support Report").build(story)
    return buf.getvalue()
