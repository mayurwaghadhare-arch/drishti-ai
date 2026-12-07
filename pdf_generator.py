from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle


def get_action_protocol(severity_grade: str, confidence_score: float, risk_zone: str) -> str:
    if risk_zone == "Red":
        if confidence_score < 55.0:
            return (
                f"Confidence ({confidence_score:.1f}%) is below the 55% safety gate. "
                "Flagged as ambiguous/low-quality scan: escalate for mandatory specialist review or retake fundus image."
            )
        return (
            f"High-risk finding ({severity_grade}). Mandatory urgent ophthalmologist referral recommended."
        )
    if risk_zone == "Yellow":
        if confidence_score < 55.0:
            return (
                f"Borderline confidence ({confidence_score:.1f}%) with {severity_grade}. "
                "Schedule specialist review and verify scan clarity."
            )
        return (
            f"Moderate DR indicator ({severity_grade}) with {confidence_score:.1f}% confidence. "
            "Schedule specialist ophthalmic evaluation."
        )
    return (
        f"Low-risk screening result ({severity_grade}) with {confidence_score:.1f}% confidence. "
        "Continue routine monitoring and standard screening schedule."
    )


def generate_clinical_pdf(
    filename: str,
    patient_id: str,
    severity_grade: str,
    confidence_score: float,
    risk_zone: str,
    screening_date: str | None = None,
):
    if not screening_date:
        screening_date = datetime.now().strftime("%Y-%m-%d %H:%M")

    doc = SimpleDocTemplate(
        filename,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40,
    )

    story = []
    styles = getSampleStyleSheet()

    PRIMARY_COLOR = colors.HexColor("#0f172a")
    SECONDARY_COLOR = colors.HexColor("#0d9488")
    TEXT_COLOR = colors.HexColor("#334155")

    if risk_zone == "Green":
        ZONE_BG = colors.HexColor("#dcfce7")
        ZONE_FG = colors.HexColor("#166534")
    elif risk_zone == "Yellow":
        ZONE_BG = colors.HexColor("#fef9c3")
        ZONE_FG = colors.HexColor("#854d0e")
    else:
        ZONE_BG = colors.HexColor("#fee2e2")
        ZONE_FG = colors.HexColor("#991b1b")

    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=20,
        textColor=PRIMARY_COLOR,
        spaceAfter=4,
    )

    subtitle_style = ParagraphStyle(
        "DocSubTitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        textColor=SECONDARY_COLOR,
        spaceAfter=15,
    )

    section_heading = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        textColor=PRIMARY_COLOR,
        spaceBefore=12,
        spaceAfter=6,
    )

    normal_style = ParagraphStyle(
        "NormalText",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        textColor=TEXT_COLOR,
        leading=14,
    )

    story.append(Paragraph("DrishtiAI Clinical Triage Report", title_style))
    story.append(Paragraph("AI-Assisted Retinal Screening & Risk Stratification Framework | YCCE", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=SECONDARY_COLOR, spaceAfter=15))

    data = [
        [
            Paragraph("<b>Patient ID:</b>", normal_style),
            Paragraph(str(patient_id), normal_style),
            Paragraph("<b>Screening Date:</b>", normal_style),
            Paragraph(str(screening_date), normal_style),
        ],
        [
            Paragraph("<b>Severity Grade:</b>", normal_style),
            Paragraph(str(severity_grade), normal_style),
            Paragraph("<b>Confidence Score:</b>", normal_style),
            Paragraph(f"{confidence_score:.1f}%", normal_style),
        ],
    ]

    summary_table = Table(data, colWidths=[100, 150, 100, 150])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 15))

    story.append(Paragraph("Clinical Risk Stratification", section_heading))
    action_msg = get_action_protocol(severity_grade, confidence_score, risk_zone)
    triage_text = (
        f"<b>Assigned Risk Zone: {risk_zone} Zone</b><br/>"
        f"Action Protocol: {action_msg}"
    )
    triage_table = Table([[Paragraph(triage_text, normal_style)]], colWidths=[500])
    triage_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), ZONE_BG),
                ("TEXTCOLOR", (0, 0), (-1, -1), ZONE_FG),
                ("BOX", (0, 0), (-1, -1), 1, ZONE_FG),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ]
        )
    )
    story.append(triage_table)
    story.append(Spacer(1, 15))

    story.append(Paragraph("Diagnostic Observations", section_heading))
    obs_text = (
        "The retinal fundus image underwent Ben Graham circular normalization and CLAHE contrast enhancement "
        "prior to ResNet-50 classification and 55% uncertainty gating. Grad-CAM visual heatmaps highlight "
        "candidate regions of interest to support clinician verification."
    )
    story.append(Paragraph(obs_text, normal_style))
    story.append(Spacer(1, 25))

    footer_text = (
        "<i>Disclaimer: This document is generated automatically by the DrishtiAI Phase-2 Clinical Decision "
        "Support System. It serves as a preliminary triage aid and requires final verification by a qualified ophthalmologist.</i>"
    )
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#cbd5e1"), spaceAfter=10))
    story.append(Paragraph(footer_text, ParagraphStyle("Footer", parent=normal_style, fontSize=8, textColor=colors.HexColor("#64748b"))))

    doc.build(story)