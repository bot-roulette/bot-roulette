"""Writes maya_chen_cv.pdf, a fictional CV to try `bot-roulette cv` with,
into the current folder.

Needs reportlab (pip install reportlab). Nothing else in the project does,
so requirements.txt leaves it out.
"""

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, HRFlowable, KeepTogether
)

doc = SimpleDocTemplate(
    "maya_chen_cv.pdf",
    pagesize=letter,
    rightMargin=0.8 * inch,
    leftMargin=0.8 * inch,
    topMargin=0.65 * inch,
    bottomMargin=0.65 * inch,
)

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(
    name="Name", parent=styles["Title"], fontName="Helvetica-Bold",
    fontSize=26, leading=30, alignment=TA_LEFT,
    textColor=colors.HexColor("#183B4E"), spaceAfter=3,
))
styles.add(ParagraphStyle(
    name="Contact", parent=styles["Normal"], fontSize=10.5, leading=15,
    textColor=colors.HexColor("#475569"), spaceAfter=5,
))
styles.add(ParagraphStyle(
    name="Section", parent=styles["Heading2"], fontSize=13, leading=16,
    textColor=colors.HexColor("#176B70"), spaceBefore=14, spaceAfter=5,
))
styles.add(ParagraphStyle(
    name="Body", parent=styles["BodyText"], fontSize=10.5, leading=15,
    spaceAfter=4,
))
styles.add(ParagraphStyle(
    name="Job", parent=styles["BodyText"], fontSize=11, leading=15,
    spaceBefore=5, spaceAfter=3,
))
styles.add(ParagraphStyle(
    name="Small", parent=styles["BodyText"], fontSize=9.5, leading=13,
    textColor=colors.HexColor("#475569"), spaceAfter=3,
))

story = [
    Paragraph("Maya Chen", styles["Name"]),
    Paragraph(
        "Portland, OR | maya.chen@example.com | Fictional sample CV",
        styles["Contact"],
    ),
    HRFlowable(width="100%", color=colors.HexColor("#176B70"), thickness=1),
    Paragraph("Professional Summary", styles["Section"]),
    Paragraph(
        "Project coordinator with experience supporting community programs "
        "and creative teams. Coordinates schedules, events, documentation, "
        "and stakeholder communication from planning through delivery. "
        "Recognized for reliable follow-through, clear writing, and keeping "
        "multiple workstreams organized.",
        styles["Body"],
    ),

    Paragraph("Professional Experience", styles["Section"]),
    KeepTogether([
        Paragraph(
            "<b>Project Coordinator</b> | Northstar Community Studio, Portland, OR"
            "<br/><font color='#475569'>2023-Present</font>",
            styles["Job"],
        ),
        Paragraph(
            "- Coordinate timelines, task lists, and weekly check-ins for a "
            "team of six across three community programs.<br/>"
            "- Organize 10-15 workshops and public events per year, handling "
            "registration, venue logistics, materials, and vendor communication.<br/>"
            "- Prepare agendas, meeting notes, status summaries, and participant "
            "communications for internal and external audiences.<br/>"
            "- Maintain program records and compile survey feedback for quarterly "
            "planning reviews.<br/>"
            "- Helped standardize event checklists, reducing last-minute "
            "preparation requests across the team.",
            styles["Body"],
        ),
    ]),
    KeepTogether([
        Paragraph(
            "<b>Administrative Assistant</b> | Cedar &amp; Finch Design, Portland, OR"
            "<br/><font color='#475569'>2021-2023</font>",
            styles["Job"],
        ),
        Paragraph(
            "- Managed calendars and scheduled client meetings for a team of "
            "four designers.<br/>"
            "- Formatted proposals, maintained client files, and routed invoices "
            "for approval.<br/>"
            "- Coordinated travel, meeting materials, and routine correspondence.<br/>"
            "- Improved shared-folder organization so staff could locate current "
            "project documents more consistently.",
            styles["Body"],
        ),
    ]),
    KeepTogether([
        Paragraph(
            "<b>Program Support Intern</b> | Riverbend Arts Collective, Portland, OR"
            "<br/><font color='#475569'>Summer 2020</font>",
            styles["Job"],
        ),
        Paragraph(
            "- Assisted with community event setup, attendee check-in, and "
            "post-event surveys.<br/>"
            "- Updated contact lists and entered program information into "
            "shared spreadsheets.",
            styles["Body"],
        ),
    ]),

    Paragraph("Selected Projects", styles["Section"]),
    Paragraph(
        "<b>Workshop Registration Refresh</b> - Helped revise confirmation "
        "emails and tracking sheets for a recurring workshop series, making "
        "attendee counts and follow-up tasks easier for staff to monitor.",
        styles["Body"],
    ),
    Paragraph(
        "<b>Community Feedback Summary</b> - Organized participant survey "
        "responses into a concise report with recurring themes and practical "
        "suggestions for future events.",
        styles["Body"],
    ),

    Paragraph("Education", styles["Section"]),
    Paragraph(
        "<b>Bachelor of Arts in Communication</b><br/>"
        "Western Valley University | 2021",
        styles["Body"],
    ),

    Paragraph("Skills", styles["Section"]),
    Paragraph(
        "<b>Coordination:</b> Scheduling, event logistics, task tracking, "
        "meeting support<br/>"
        "<b>Communication:</b> Client correspondence, editing, status updates, "
        "participant outreach<br/>"
        "<b>Tools:</b> Google Workspace, Microsoft Office, Trello, Zoom",
        styles["Body"],
    ),

    Paragraph("Additional Experience", styles["Section"]),
    Paragraph(
        "<b>Volunteer Event Helper</b> | Portland Neighborhood Garden Network"
        " | 2022-Present<br/>"
        "Assist with seasonal community events and help prepare printed "
        "materials and attendee sign-in.",
        styles["Body"],
    ),
]

doc.build(story)