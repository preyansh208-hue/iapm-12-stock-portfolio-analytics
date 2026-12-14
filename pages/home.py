import streamlit as st
import textwrap
from html import escape


# ============================================================
# 1. PROJECT INFORMATION
# ============================================================

PROJECT_TITLE = "FINANCIAL ANALYTICS PROJECT"

PROJECT_TAGLINE = "From Financial Data to Analytical Insights"

PROJECT_DESCRIPTION = (
    "An integrated financial analysis environment designed to "
    "analyse financial markets, evaluate portfolio performance, "
    "assess banking operations, test trading strategies and "
    "apply advanced econometric models."
)

INSTITUTION = "SVKM'S NMIMS"
CAMPUS = "INDORE CAMPUS"
SCHOOL = "SCHOOL OF BUSINESS MANAGEMENT"

PROGRAM = "MASTER OF BUSINESS ADMINISTRATION"
SPECIALISATION = "FINANCE & ANALYTICS"

# Replace these with your actual group members' names.

TEAM_MEMBERS = [
    "Preyansh Parashar",
    "Himesh Singhi",
    "Harshita Jain",
]


# ============================================================
# 2. IMAGE URLS
# ============================================================

NMIMS_LOGO_URL = (
    "https://www.mbarendezvous.com/images/"
    "top-stories-img/bannerimage_1667625104.jpg"
)

CAMPUS_IMAGE_URL = (
    "https://nmims.edu/npat/images/about5.webp"
)


# ============================================================
# 3. HTML RENDERING FUNCTION
# ============================================================

def render_html(content):
    """
    Renders custom HTML directly using Streamlit's st.html().
    This avoids Markdown interpreting HTML as code blocks.
    """

    clean_content = textwrap.dedent(content).strip()

    if clean_content:
        st.html(clean_content)


# ============================================================
# 4. PAGE DESIGN AND CSS
# ============================================================

render_html("""
<style>

/* ========================================================
   MAIN BACKGROUND
======================================================== */

.stApp {
    background:
        radial-gradient(
            circle at 90% 5%,
            rgba(180, 44, 58, 0.13),
            transparent 30%
        ),
        linear-gradient(
            135deg,
            #081321 0%,
            #101D31 55%,
            #0A1422 100%
        );
}

.block-container {
    max-width: 1300px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}


/* ========================================================
   SIDEBAR
======================================================== */

section[data-testid="stSidebar"] {
    background: #101A2C;
    border-right: 1px solid rgba(255,255,255,0.08);
}


/* ========================================================
   UNIVERSITY HEADER
======================================================== */

.university-label {
    color: #AEBBD0;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
}

.university-name {
    color: #FFFFFF;
    font-size: 27px;
    font-weight: 850;
    letter-spacing: 1px;
}

.campus-name {
    color: #E15A68;
    font-size: 13px;
    font-weight: 800;
    letter-spacing: 4px;
    margin-top: 6px;
}

.school-name {
    color: #AEBBD0;
    font-size: 11px;
    letter-spacing: 1.8px;
    margin-top: 9px;
}

.header-line {
    height: 1px;
    margin: 25px 0 30px 0;

    background: linear-gradient(
        90deg,
        #CA3446,
        rgba(255,255,255,0.15),
        transparent
    );
}


/* ========================================================
   HERO SECTION
======================================================== */

.hero-card {
    background: linear-gradient(
        120deg,
        #192B43,
        #101D31 70%,
        #202B40
    );

    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 22px;

    padding: 42px 38px;
    min-height: 360px;

    box-shadow: 0 20px 60px rgba(0,0,0,0.24);
}

.hero-eyebrow {
    color: #E15B68;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 3px;

    margin-bottom: 22px;
}

.hero-title {
    color: #FFFFFF;
    font-size: clamp(38px, 5vw, 61px);
    font-weight: 900;
    line-height: 1.05;
    letter-spacing: 1px;

    margin-bottom: 18px;
}

.hero-title span {
    color: #E34B5B;
}

.hero-subtitle {
    color: #E5EAF2;
    font-size: 21px;
    font-weight: 650;
    line-height: 1.5;

    margin-bottom: 18px;
}

.hero-description {
    color: #AEBBD0;
    font-size: 14px;
    line-height: 1.9;
}

.hero-tag {
    display: inline-block;

    background: rgba(207,49,65,0.15);
    color: #F08089;

    border: 1px solid rgba(224,75,89,0.35);
    border-radius: 30px;

    padding: 9px 16px;

    font-size: 10px;
    font-weight: 750;
    letter-spacing: 1.5px;

    margin-top: 22px;
}


/* ========================================================
   CAMPUS IMAGE
======================================================== */

.campus-caption {
    text-align: center;
    color: #91A2B8;

    font-size: 10px;
    letter-spacing: 2px;

    margin-top: 10px;
}


/* ========================================================
   SECTION HEADINGS
======================================================== */

.section-kicker {
    color: #DF5967;

    font-size: 11px;
    font-weight: 800;
    letter-spacing: 3px;
    text-transform: uppercase;

    margin-bottom: 7px;
}

.section-heading {
    color: #FFFFFF;

    font-size: 27px;
    font-weight: 800;

    margin-bottom: 6px;
}

.section-description {
    color: #9EADC0;

    font-size: 13px;
    line-height: 1.7;

    margin-bottom: 20px;
}


/* ========================================================
   MODULE CARDS
======================================================== */

.module-card {
    background: linear-gradient(
        145deg,
        #192B43,
        #111E31
    );

    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 15px;

    padding: 23px 19px;

    min-height: 175px;
    height: 100%;

    transition: all 0.25s ease;
}

.module-card:hover {
    transform: translateY(-4px);

    border-color: rgba(225,91,104,0.55);

    box-shadow: 0 12px 28px rgba(0,0,0,0.22);
}

.module-number {
    color: #E15B68;

    font-size: 11px;
    font-weight: 850;
    letter-spacing: 2px;

    margin-bottom: 13px;
}

.module-title {
    color: #FFFFFF;

    font-size: 17px;
    font-weight: 750;

    margin-bottom: 9px;
}

.module-description {
    color: #A8B6C9;

    font-size: 12px;
    line-height: 1.8;
}


/* ========================================================
   PROJECT TEAM
======================================================== */

.team-panel {
    background: linear-gradient(
        135deg,
        #192B43,
        #111D30
    );

    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 19px;

    padding: 28px;
}

.team-member {
    display: flex;
    align-items: center;
    gap: 14px;

    background: rgba(255,255,255,0.045);

    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 11px;

    padding: 14px 16px;
    margin-bottom: 10px;
}

.member-number {
    background: #B92D3D;
    color: #FFFFFF;

    width: 34px;
    height: 34px;

    border-radius: 50%;

    display: flex;
    justify-content: center;
    align-items: center;

    font-size: 11px;
    font-weight: 800;

    flex-shrink: 0;
}

.member-name {
    color: #FFFFFF;
    font-size: 14px;
    font-weight: 650;
}


/* ========================================================
   ACADEMIC PANEL
======================================================== */

.academic-panel {
    text-align: center;
    padding: 30px 15px;
}

.academic-title {
    color: #FFFFFF;

    font-size: 29px;
    font-weight: 900;
    line-height: 1.4;

    margin-top: 16px;
}

.academic-title span {
    color: #E34B5B;
}

.academic-description {
    color: #A8B6C9;

    font-size: 13px;
    line-height: 1.9;

    margin-top: 18px;
}

.academic-divider {
    width: 85px;
    height: 3px;

    background: #C93647;
    border-radius: 5px;

    margin: 25px auto;
}


/* ========================================================
   FOOTER
======================================================== */

.footer-panel {
    border-top: 1px solid rgba(255,255,255,0.12);

    padding-top: 23px;
    margin-top: 32px;
}

.footer-main {
    color: #FFFFFF;

    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
}

.footer-sub {
    color: #8D9DB3;

    font-size: 11px;
    margin-top: 7px;
}

</style>
""")


# ============================================================
# 5. UNIVERSITY HEADER
# ============================================================

logo_col, identity_col = st.columns(
    [1, 2.5],
    vertical_alignment="center"
)

with logo_col:

    st.image(
        NMIMS_LOGO_URL,
        width=125
    )


with identity_col:

    render_html(f"""
    <div style="text-align:right; padding:10px 5px;">

        <div class="university-label">
            {escape(INSTITUTION)}
        </div>

        <div class="university-name">
            DEEMED-TO-BE UNIVERSITY
        </div>

        <div class="campus-name">
            {escape(CAMPUS)}
        </div>

        <div class="school-name">
            {escape(SCHOOL)}
        </div>

    </div>
    """)


render_html("""
<div class="header-line"></div>
""")


# ============================================================
# 6. MAIN HERO / COVER SECTION
# ============================================================

hero_left, hero_right = st.columns(
    [1.35, 1],
    gap="large",
    vertical_alignment="center"
)


with hero_left:

    render_html(f"""
    <div class="hero-card">

        <div class="hero-eyebrow">
            FINANCE • MARKETS • ANALYTICS
        </div>

        <div class="hero-title">
            FINANCIAL<br>
            ANALYTICS<span>.</span>
        </div>

        <div class="hero-subtitle">
            PROJECT
        </div>

        <div class="hero-description">
            {escape(PROJECT_TAGLINE)}
            <br><br>
            {escape(PROJECT_DESCRIPTION)}
        </div>

        <div class="hero-tag">
            MBA • FINANCE & ANALYTICS
        </div>

    </div>
    """)


with hero_right:

    st.image(
        CAMPUS_IMAGE_URL,
        use_container_width=True
    )

    render_html("""
    <div class="campus-caption">
        SVKM'S NMIMS • INDORE CAMPUS
    </div>
    """)


# ============================================================
# 7. PROJECT OVERVIEW
# ============================================================

render_html("""
<div style="height:38px"></div>

<div class="section-kicker">
    PROJECT OVERVIEW
</div>

<div class="section-heading">
    One Financial Analytics Ecosystem.
</div>

<div class="section-description">
    Four interconnected areas of financial analysis,
    research and decision support.
</div>
""")


# ============================================================
# 8. FOUR ANALYTICAL MODULES
# ============================================================

modules = [
    (
        "01",
        "Portfolio Analytics",
        "Analyse historical returns, portfolio performance, "
        "risk measures, stock correlations and portfolio optimisation."
    ),

    (
        "02",
        "Banking Analytics",
        "Evaluate growth, profitability, asset quality, "
        "liquidity and comparative performance across banks."
    ),

    (
        "03",
        "Algorithmic Trading",
        "Study technical indicators, trading signals, "
        "strategy backtesting and simulated performance."
    ),

    (
        "04",
        "Advanced Financial Models",
        "Apply stationarity tests, GARCH volatility models, "
        "VAR, Granger causality, Johansen cointegration and VECM."
    ),
]


module_columns = st.columns(
    4,
    gap="medium"
)


for column, module in zip(module_columns, modules):

    number, title, description = module

    with column:

        render_html(f"""
        <div class="module-card">

            <div class="module-number">
                MODULE {escape(number)}
            </div>

            <div class="module-title">
                {escape(title)}
            </div>

            <div class="module-description">
                {escape(description)}
            </div>

        </div>
        """)


# ============================================================
# 9. PROJECT TEAM
# ============================================================

render_html("""
<div style="height:38px"></div>
""")


team_left, team_right = st.columns(
    [1.15, 0.85],
    gap="large",
    vertical_alignment="center"
)


# Generate group-member cards.

members_html = ""

for index, member in enumerate(TEAM_MEMBERS, start=1):

    members_html += f"""
    <div class="team-member">

        <div class="member-number">
            {index:02d}
        </div>

        <div class="member-name">
            {escape(member)}
        </div>

    </div>
    """


with team_left:

    render_html(f"""
    <div class="team-panel">

        <div class="section-kicker">
            PROJECT CONTRIBUTORS
        </div>

        <div class="section-heading">
            Project Team
        </div>

        <div class="section-description">
            Prepared by
        </div>

        {members_html}

    </div>
    """)


with team_right:

    render_html(f"""
    <div class="academic-panel">

        <div style="
            color:#DF5967;
            font-size:11px;
            font-weight:800;
            letter-spacing:3px;
        ">
            ACADEMIC PROJECT
        </div>

        <div class="academic-title">
            Turning Data Into
            <span>Decisions.</span>
        </div>

        <div class="academic-description">
            {escape(PROGRAM)}<br>
            {escape(SPECIALISATION)}<br><br>
            {escape(INSTITUTION)}<br>
            {escape(CAMPUS)}<br>
            {escape(SCHOOL)}
        </div>

        <div class="academic-divider"></div>

        <div style="
            color:#8294AC;
            font-size:11px;
            letter-spacing:1.5px;
        ">
            RESEARCH • FINANCE • ANALYTICS
        </div>

    </div>
    """)


# ============================================================
# 10. FOOTER
# ============================================================

render_html("""
<div class="footer-panel">

    <div class="footer-main">
        SVKM'S NMIMS
    </div>

    <div class="footer-sub">
        SCHOOL OF BUSINESS MANAGEMENT |
        INDORE CAMPUS |
        FINANCIAL ANALYTICS PROJECT
    </div>

</div>
""")