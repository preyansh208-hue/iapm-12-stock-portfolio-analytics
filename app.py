import streamlit as st

# Application configuration
st.set_page_config(
    page_title="Finance Analytics Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Common sidebar branding
with st.sidebar:

    st.markdown("## FINANCE LAB")

    st.caption(
        "Financial Research & Analytics"
    )

    st.divider()


# Define the Home page
home = st.Page(
    "pages/home.py",
    title="Home",
    icon="🏠",
    default=True
)

# Define portfolio analytics page
portfolio = st.Page(
    "pages/portfolio_analytics.py",
    title="12-Stock Portfolio",
    icon="📊"
)

# Define banking analytics page
banking = st.Page(
    "pages/banking_analytics.py",
    title="Banking Analytics",
    icon="🏦"
)

# Define algorithmic trading page
trading = st.Page(
    "pages/algorithmic_trading.py",
    title="Algorithmic Trading",
    icon="📈"
)

# Define advanced models page
advanced = st.Page(
    "pages/advanced_models.py",
    title="Advanced Models",
    icon="🧠"
)

# Create navigation menu
page = st.navigation(
    {
        "Overview": [home],

        "Research Modules": [
            portfolio,
            banking,
            trading
        ],

        "Quantitative Tools": [
            advanced
        ]
    },
    position="sidebar"
)

# Display the selected page
page.run()