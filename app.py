"""TalentVault — Landing Page (app.py).

Public-facing marketing page for Athletes, Brands, and Academies.
Shows sneak-peek dashboard previews to drive sign-ups.
Dashboard is ONLY accessible after complete signup.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from dotenv import load_dotenv

load_dotenv()  # Load .env before importing auth

from src.dashboard.auth import authenticate as _authenticate, _make_token, AuthError


def _login_user(email: str, password: str, user_type: str) -> bool:
    """Check credentials against session state (new users) or test accounts.

    For demo: new signup users stored in session_state, test accounts from .env.
    """
    # Check session state first (newly signed-up users)
    stored_email = st.session_state.get("user_email")
    stored_password = st.session_state.get("user_password")
    stored_type = st.session_state.get("user_type")

    if stored_email and stored_email.lower() == email.lower() and stored_type == user_type:
        if stored_password == password:
            return True
        else:
            raise AuthError("Invalid email or password.")

    # Fall back to hardcoded test accounts
    return _authenticate(email, password, user_type)

# ---------- CONFIG ----------
st.set_page_config(
    page_title="TalentVault — Where Talent Gets Discovered",
    page_icon="🔐",
    layout="wide",
)

# ---------- SESSION STATE ----------
for key, default in [
    ("signup_step", 0),
    ("user_type", None),
    ("signup_complete", False),
    ("test_email", None),
    ("signin_step", 0),
    ("signin_error", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ---------- CONSTANTS ----------
COUNTRIES = [
    "Brunei", "Cambodia", "Indonesia", "Laos", "Malaysia",
    "Myanmar", "Philippines", "Singapore", "Thailand", "Vietnam", "Other",
]
SPORTS_LIST = [
    "Athletics (Track & Field)", "Swimming", "Football (Soccer)",
    "Basketball", "Badminton", "Tennis", "Volleyball", "Boxing",
    "Weightlifting", "Gymnastics", "Cycling", "Esports", "Other",
]
INDUSTRY_LIST = [
    "Sportswear & Apparel", "Food & Beverage", "Electronics", "Automotive",
    "Telecommunications", "Banking & Finance", "Healthcare", "Energy", "Other",
]
COMPANY_SIZE_LIST = ["Startup (1–50)", "SME (51–500)", "Large Enterprise (500+)", "Multinational"]


# ============================================================
# SECTION 1 — HERO
# ============================================================
def render_hero():
    col1, col2 = st.columns([1, 1], gap="large")
    with col1:
        st.markdown("# 🔐 TalentVault")
        st.markdown(
            "### *Where Undiscovered Talent Meets Its Moment*\n\n"
            "The AI-powered talent scouting platform built for ASEAN's "
            "amateur sports ecosystem — connecting athletes to brands, "
            "academies to scouts, and dreams to opportunities."
        )
        st.markdown("")
        if st.session_state.signup_step == 0 and st.session_state.signin_step == 0:
            st.markdown("🚀 **Get started — scroll down to sign up or sign in.**")
        else:
            if st.button("← Back to Home", use_container_width=True):
                st.session_state.signup_step = 0
                st.session_state.signin_step = 0
                st.session_state.signin_error = None
                st.rerun()

    with col2:
        st.image(
            "https://images.unsplash.com/photo-1461896836934-ffe607ba8211?w=800&q=80",
            caption="AI Talent Scouting — Demo Environment",
            use_container_width=True,
        )
        st.caption("Photo: Unsplash")

    st.info(
        "**Demo Environment** — This platform runs on synthetic athlete data "
        "to demonstrate a real ML pipeline (K-means + PCA + XGBoost + SHAP). "
        "The algorithms work exactly as in production; the data does not represent "
        "real athletes, brands, or academies."
    )


# ============================================================
# SECTION 1.5 — USP
# ============================================================
def render_usp():
    st.markdown("---")
    st.markdown("### Our Edge Over Traditional Scouting")
    u1, u2, u3 = st.columns(3, gap="large")

    with u1:
        st.markdown("#### ⚡ Speed")
        st.markdown(
            "What takes scouts 6 months of travel and watching matches, "
            "our AI does in **seconds** — analyzing performance data, "
            "social media engagement, and growth trajectories to surface "
            "the top 5% of athletes you would otherwise miss."
        )
    with u2:
        st.markdown("#### 🎯 Precision")
        st.markdown(
            "Traditional scouting relies on subjective observation. "
            "TalentVault's ML pipeline delivers **objective, data-driven scores** "
            "across 5 career pathways — eliminating gut feel and regional bias "
            "from your talent decisions."
        )
    with u3:
        st.markdown("#### 🌏 ASEAN Coverage")
        st.markdown(
            "The only platform purpose-built for ASEAN's 700M+ population "
            "and its unique mix of emerging sports markets — with compliance "
            "built-in for minor athlete protections across 10 jurisdictions."
        )

    st.markdown("---")


# ============================================================
# SECTION 2 — VALUE PROPS
# ============================================================
def render_value_props():
    st.subheader("Why Join TalentVault?")

    c1, c2, c3 = st.columns(3, gap="large")

    with c1:
        st.markdown("### 🏃 For Athletes")
        st.caption("*Your game. Amplified.*")
        for p in [
            "📊 **AI Performance Profile** — auto-generated from competition data",
            "🎯 **Get Discovered** — brands and academies see your real potential",
            "🤝 **Direct Connections** — message coaches and scouts directly",
            "💰 **Sponsorship Opportunities** — curated brand deals for your sport",
            "📈 **Career Tracking** — track your growth across seasons",
        ]:
            st.markdown(f"- {p}")

    with c2:
        st.markdown("### 🏢 For Brands & Suppliers")
        st.caption("*Access talent others can't see yet.*")
        for p in [
            "🔍 **Early Talent Detection** — spot rising athletes before competitors",
            "📊 **Data-Driven Scouting** — filter by sport, country, and score",
            "💎 **Verified Athlete Data** — real profiles with trackable metrics",
            "🎯 **Precision Marketing** — sponsor athletes matching your audience",
            "🌏 **ASEAN-Wide Reach** — 10 ASEAN markets covered",
        ]:
            st.markdown(f"- {p}")

    with c3:
        st.markdown("### 🏫 For Private Academies")
        st.caption("*Source talent. Showcase your program.*")
        for p in [
            "📋 **Recruitment Pipeline** — browse pre-vetted athletes by sport & score",
            "📢 **Program Showcase** — publish your profile to thousands of prospects",
            "🎓 **Placement Tracking** — track alumni athlete placements",
            "🔗 **Scout Network** — connect directly with brand scouts",
            "📊 **Impact Metrics** — demonstrate ROI to parents and stakeholders",
        ]:
            st.markdown(f"- {p}")


# ============================================================
# SECTION 3 — DASHBOARD PREVIEW (SNEAK PEEK)
# ============================================================
def _make_athlete_df() -> pd.DataFrame:
    np.random.seed(42)
    n = 30
    sports = ["Football", "Athletics", "Swimming", "Badminton", "Basketball"]
    countries = ["Indonesia", "Thailand", "Malaysia", "Philippines", "Vietnam", "Singapore"]
    names = [
        "Ravi K.", "Siti M.", "Jiranai T.", "Linh P.", "Ahmad F.",
        "Dian S.", "Kavin C.", "Nadira B.", "Hakim R.", "Fatin H.",
        "Budi W.", "Mei L.", "Arjun S.", "Wati N.", "J Poe",
        "Sarun P.", "Laila I.", "Fikri M.", "Nont H.", "Rina G.",
        "Danish A.", "Ying L.", "Zulaikha S.", "Kong K.", "Pim W.",
        "Arya N.", "Sasi M.", "Tariq H.", "Nila P.", "Junaidi R.",
    ]
    df = pd.DataFrame({
        "athlete_id": [f"ATH{i:03d}" for i in range(1, n + 1)],
        "name": names,
        "sport": np.random.choice(sports, n),
        "country": np.random.choice(countries, n),
        "age": np.random.randint(15, 28, n),
        "perf_score": np.round(np.random.uniform(0.45, 0.98, n), 3),
        "rec_score": np.round(np.random.uniform(0.40, 0.95, n), 3),
        "pathway": np.random.choice(["Elite", "Scholastic", "Grassroots", "Professional"], n),
    })
    return df


def _make_brand_df() -> pd.DataFrame:
    np.random.seed(99)
    n = 20
    sports = ["Football", "Athletics", "Swimming", "Badminton"]
    countries = ["Indonesia", "Thailand", "Malaysia", "Philippines"]
    names = [
        "Ravi K.", "Siti M.", "Jiranai T.", "Linh P.", "Ahmad F.",
        "Dian S.", "Kavin C.", "Nadira B.", "Hakim R.", "Fatin H.",
        "Budi W.", "Mei L.", "Arjun S.", "Wati N.", "J Poe",
        "Sarun P.", "Laila I.", "Fikri M.", "Nont H.", "Rina G.",
    ]
    df = pd.DataFrame({
        "athlete_id": [f"ATH{i:03d}" for i in range(1, n + 1)],
        "name": names,
        "sport": np.random.choice(sports, n),
        "country": np.random.choice(countries, n),
        "age": np.random.randint(16, 26, n),
        "perf_score": np.round(np.random.uniform(0.55, 0.98, n), 3),
        "brand_match": np.round(np.random.uniform(0.3, 0.95, n), 3),
        "est_reach": np.random.randint(10_000, 500_000, n),
    })
    return df


def _make_academy_df() -> pd.DataFrame:
    np.random.seed(7)
    n = 15
    sports = ["Boxing", "Football", "Athletics", "Swimming", "Badminton"]
    countries = ["Thailand", "Philippines", "Indonesia", "Malaysia", "Vietnam"]
    names = [
        "Ravi K.", "Siti M.", "Jiranai T.", "Linh P.", "Ahmad F.",
        "Dian S.", "Kavin C.", "Nadira B.", "Hakim R.", "Fatin H.",
        "Budi W.", "Mei L.", "Arjun S.", "Wati N.", "J Poe",
    ]
    df = pd.DataFrame({
        "athlete_id": [f"ATH{i:03d}" for i in range(1, n + 1)],
        "name": names,
        "sport": np.random.choice(sports, n),
        "country": np.random.choice(countries, n),
        "age": np.random.randint(14, 22, n),
        "rec_score": np.round(np.random.uniform(0.50, 0.97, n), 3),
        "placement_status": np.random.choice(
            ["Active", "Placed — Brand", "Placed — Academy", "Scholarship", "Retired"], n
        ),
    })
    return df


# ============================================================
# SECTION 4 — STATS
# ============================================================
def render_stats():
    st.markdown("---")
    cols = st.columns(4, gap="large")

    # Compute REAL metrics from the 200 synthetic athletes
    from src.data.synthetic_data import generate_athletes
    from src.agents.feature_engineering import compute_features
    from src.agents.clustering import cluster_athletes

    athletes = generate_athletes(n=200, seed=42)
    features = compute_features(athletes)
    clustered = cluster_athletes(features)

    n_athletes = len(clustered)
    n_sports = clustered["sport"].nunique()
    n_countries = clustered["country"].nunique()
    cluster_dist = clustered["cluster_label"].value_counts()
    top_cluster_pct = round(cluster_dist.iloc[0] / n_athletes * 100)

    metrics = [
        (f"{n_athletes}", "Demo Athletes"),
        (f"{n_sports}", "Sports Covered"),
        (f"{n_countries}", "ASEAN Markets"),
        (f"{top_cluster_pct}%", "Top Cluster Share"),
    ]
    for (num, label), col in zip(metrics, cols):
        with col:
            st.metric(label, num)


# ============================================================
# SECTION 5 — TESTIMONIALS
# ============================================================
def render_testimonials():
    st.markdown("---")
    st.subheader("The ML Pipeline — Real Algorithms, Synthetic Data")

    cols = st.columns(3, gap="large")

    highlights = [
        ("K-Means + PCA", "Unsupervised clustering on 19 engineered features\n5 natural athlete segments discovered automatically"),
        ("XGBoost Binary Relevance", "5 independent classifiers, 3-fold cross-validation\nPredicts career pathway probabilities with real F1 scores"),
        ("SHAP Explainability", "Top athletes get full SHAP explanations\nEvery prediction is interpretable"),
    ]

    for (title, desc), col in zip(highlights, cols):
        with col:
            st.markdown(f"### {title}")
            st.markdown(f"*{desc}*")


# ============================================================
# SECTION 6 — SIGNUP FLOW
# ============================================================
def render_signup_who():
    st.subheader("👋 Claim Your Free Account")
    st.caption("**Step 1 of 2** — Who are you?")

    c1, c2, c3 = st.columns(3, gap="large")
    choices = [
        ("athlete", "🏃", "I'm an Athlete", "I want to get discovered"),
        ("brand", "🏢", "I'm a Brand", "I want to scout & sponsor talent"),
        ("academy", "🏫", "I'm an Academy", "I want to recruit & showcase"),
    ]
    for (key, icon, label, desc), col in zip(choices, [c1, c2, c3]):
        with col:
            st.markdown(f"#### {icon} {label}")
            st.caption(desc)
            if st.button(f"Select", key=f"select_{key}", use_container_width=True):
                st.session_state.user_type = key
                st.session_state.signup_step = 10
                st.rerun()


def render_athlete_form():
    st.subheader("🏃 Athlete Sign-Up")
    st.caption("**Step 2 of 2** — Create your free profile")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        first = st.text_input("First Name *")
        sport = st.selectbox("Primary Sport *", SPORTS_LIST)
        country = st.selectbox("Country *", COUNTRIES)
    with c2:
        last = st.text_input("Last Name *")
        age = st.number_input("Age *", 10, 45, 16)
        email = st.text_input("Email Address *")
    password = st.text_input("Password *", type="password")
    password_confirm = st.text_input("Confirm Password *", type="password")

    st.markdown("---")
    b1, b2 = st.columns([1, 1])
    with b1:
        if st.button("← Back", use_container_width=True):
            st.session_state.signup_step = 1
            st.rerun()
    with b2:
        if st.button("✅ Create My Profile — It's Free!", type="primary", use_container_width=True):
            if not (first and last and email and password):
                st.error("Please fill in all required fields.")
            elif password != password_confirm:
                st.error("Passwords do not match.")
            elif len(password) < 6:
                st.error("Password must be at least 6 characters.")
            else:
                st.session_state.user_email = email
                st.session_state.user_password = password
                st.session_state.user_type = "athlete"
                st.session_state.signup_complete = True
                st.session_state.signup_step = 20
                st.rerun()


def render_brand_form():
    st.subheader("🏢 Brand Sign-Up")
    st.caption("**Step 2 of 2** — Register your company")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        company = st.text_input("Company / Brand Name *")
        industry = st.selectbox("Industry *", INDUSTRY_LIST)
    with c2:
        contact = st.text_input("Contact Person *")
        size = st.selectbox("Company Size *", COMPANY_SIZE_LIST)
    email = st.text_input("Business Email *")
    password = st.text_input("Password *", type="password")
    password_confirm = st.text_input("Confirm Password *", type="password")

    st.markdown("---")
    b1, b2 = st.columns([1, 1])
    with b1:
        if st.button("← Back", use_container_width=True):
            st.session_state.signup_step = 1
            st.rerun()
    with b2:
        if st.button("✅ Register My Brand — It's Free!", type="primary", use_container_width=True):
            if not (company and contact and email and password):
                st.error("Please fill in all required fields.")
            elif password != password_confirm:
                st.error("Passwords do not match.")
            elif len(password) < 6:
                st.error("Password must be at least 6 characters.")
            else:
                st.session_state.user_email = email
                st.session_state.user_password = password
                st.session_state.user_type = "brand"
                st.session_state.signup_complete = True
                st.session_state.signup_step = 20
                st.rerun()


def render_academy_form():
    st.subheader("🏫 Academy Sign-Up")
    st.caption("**Step 2 of 2** — Register your institution")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        academy = st.text_input("Academy Name *")
        sports = st.multiselect("Sports Offered *", SPORTS_LIST)
    with c2:
        contact = st.text_input("Contact Person *")
        country = st.selectbox("Country *", COUNTRIES)
    email = st.text_input("Business Email *")
    password = st.text_input("Password *", type="password")
    password_confirm = st.text_input("Confirm Password *", type="password")

    st.markdown("---")
    b1, b2 = st.columns([1, 1])
    with b1:
        if st.button("← Back", use_container_width=True):
            st.session_state.signup_step = 1
            st.rerun()
    with b2:
        if st.button("✅ Register My Academy — It's Free!", type="primary", use_container_width=True):
            if not (academy and contact and email and sports and password):
                st.error("Please fill in all required fields.")
            elif password != password_confirm:
                st.error("Passwords do not match.")
            elif len(password) < 6:
                st.error("Password must be at least 6 characters.")
            else:
                st.session_state.user_email = email
                st.session_state.user_password = password
                st.session_state.user_type = "academy"
                st.session_state.signup_complete = True
                st.session_state.signup_step = 20
                st.rerun()


def render_success():
    st.balloons()
    labels = {
        "athlete": "🏃 Athlete",
        "brand": "🏢 Brand",
        "academy": "🏫 Academy",
    }
    st.success("## ✅ You're in! Welcome to TalentVault.")
    st.markdown(
        f"**Your account:** `{st.session_state.test_email}`  \n"
        f"**Account type:** {labels.get(st.session_state.user_type, '—')}"
    )
    st.markdown("---")
    st.info(
        "🎉 **Congratulations! Your account is ready.**\n\n"
        "- Explore your personalized dashboard below\n"
        "- Complete your profile or company page\n"
        "- Browse athletes / brands / academies in your network\n"
        "- Make your first connection today!"
    )
    if st.button("🔐 Enter My Dashboard →", type="primary", use_container_width=True):
        # Redirect to dashboard page
        st.session_state.signup_step = 0
        st.session_state.user_type = None
        st.rerun()


# ============================================================
# SIGN-IN FLOW
# ============================================================
USER_TYPE_LABELS = {
    "athlete": "🏃 Athlete",
    "brand": "🏢 Brand",
    "academy": "🏫 Academy",
}


def render_signin():
    """Sign-in flow router."""
    step = st.session_state.signin_step

    if step == 1:
        render_hero()
        st.markdown("")
        st.markdown("---")
        render_signin_who()

    elif step == 10:
        render_hero()
        st.markdown("")
        st.markdown("---")
        ut = st.session_state.user_type
        if ut == "athlete":
            render_signin_form_athlete()
        elif ut == "brand":
            render_signin_form_brand()
        elif ut == "academy":
            render_signin_form_academy()


def render_signin_who():
    st.subheader("🔑 Sign In to Your Account")
    st.caption("Step 1 of 2 — Select your account type")

    c1, c2, c3 = st.columns(3, gap="large")
    choices = [
        ("athlete", "🏃", "Athlete Account", "I have an athlete profile"),
        ("brand", "🏢", "Brand Account", "I'm a registered brand"),
        ("academy", "🏫", "Academy Account", "I'm a registered academy"),
    ]
    for (key, icon, label, desc), col in zip(choices, [c1, c2, c3]):
        with col:
            st.markdown(f"#### {icon} {label}")
            st.caption(desc)
            if st.button(f"Continue", key=f"signin_select_{key}", use_container_width=True):
                st.session_state.user_type = key
                st.session_state.signin_step = 10
                st.session_state.signin_error = None
                st.rerun()

    st.markdown("")
    st.caption("Don't have an account? [Sign up →](#subscribe)")


def render_signin_form_athlete():
    st.subheader("🏃 Athlete Sign In")
    st.caption("Step 2 of 2 — Enter your credentials")

    email = st.text_input("Email Address *", key="signin_email_athlete")
    password = st.text_input("Password *", type="password", key="signin_password_athlete")

    if st.session_state.get("signin_error"):
        st.error(st.session_state.signin_error)

    b1, b2 = st.columns([1, 1])
    with b1:
        if st.button("← Back", use_container_width=True):
            st.session_state.signin_step = 1
            st.session_state.signin_error = None
            st.rerun()
    with b2:
        if st.button("🔐 Sign In", type="primary", use_container_width=True):
            try:
                _login_user(email, password, "athlete")
                st.session_state.test_email = email
                st.session_state.user_type = "athlete"
                st.session_state.session_token = _make_token(email)
                st.session_state.signup_complete = True
                st.session_state.signin_step = 0
                st.session_state.signin_error = None
                st.rerun()
            except AuthError as e:
                st.session_state.signin_error = str(e)
                st.rerun()


def render_signin_form_brand():
    st.subheader("🏢 Brand Sign In")
    st.caption("Step 2 of 2 — Enter your credentials")

    email = st.text_input("Business Email *", key="signin_email_brand")
    password = st.text_input("Password *", type="password", key="signin_password_brand")

    if st.session_state.get("signin_error"):
        st.error(st.session_state.signin_error)

    b1, b2 = st.columns([1, 1])
    with b1:
        if st.button("← Back", use_container_width=True):
            st.session_state.signin_step = 1
            st.session_state.signin_error = None
            st.rerun()
    with b2:
        if st.button("🔐 Sign In", type="primary", use_container_width=True):
            try:
                _login_user(email, password, "brand")
                st.session_state.test_email = email
                st.session_state.user_type = "brand"
                st.session_state.session_token = _make_token(email)
                st.session_state.signup_complete = True
                st.session_state.signin_step = 0
                st.session_state.signin_error = None
                st.rerun()
            except AuthError as e:
                st.session_state.signin_error = str(e)
                st.rerun()


def render_signin_form_academy():
    st.subheader("🏫 Academy Sign In")
    st.caption("Step 2 of 2 — Enter your credentials")

    email = st.text_input("Business Email *", key="signin_email_academy")
    password = st.text_input("Password *", type="password", key="signin_password_academy")

    if st.session_state.get("signin_error"):
        st.error(st.session_state.signin_error)

    b1, b2 = st.columns([1, 1])
    with b1:
        if st.button("← Back", use_container_width=True):
            st.session_state.signin_step = 1
            st.session_state.signin_error = None
            st.rerun()
    with b2:
        if st.button("🔐 Sign In", type="primary", use_container_width=True):
            try:
                _login_user(email, password, "academy")
                st.session_state.test_email = email
                st.session_state.user_type = "academy"
                st.session_state.session_token = _make_token(email)
                st.session_state.signup_complete = True
                st.session_state.signin_step = 0
                st.session_state.signin_error = None
                st.rerun()
            except AuthError as e:
                st.session_state.signin_error = str(e)
                st.rerun()


# ============================================================
# DASHBOARD PREVIEW (shown after user selects account type)
# ============================================================
def _render_athlete_preview():
    """Athlete-specific dashboard preview for landing page."""
    ath_df = _make_athlete_df()

    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Your Performance Score", "0.84", "↑ 0.03 this month")
    with m2:
        st.metric("Recommendation Score", "0.79", "Top 18%")
    with m3:
        st.metric("Profile Views", "247", "↑ 42 this week")

    st.markdown("")

    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        st.markdown("**📊 Skill Breakdown — You vs. Top Athletes**")
        categories = ["Speed", "Endurance", "Technique", "Teamwork", "Mental"]
        you = [78, 85, 72, 68, 81]
        top_avg = [88, 90, 85, 82, 79]
        fig = go.Figure()
        fig.add_trace(go.Bar(name="You", x=categories, y=you, marker_color="#4F8EF7", width=0.35))
        fig.add_trace(go.Bar(name="Top Athletes Avg", x=categories, y=top_avg, marker_color="#AAAAAA", width=0.35))
        fig.update_layout(
            barmode="group", height=260,
            margin=dict(l=20, r=20, t=20, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        fig.update_yaxes(range=[0, 100])
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("**🎯 Your Career Pathway Predictions**")
        pathways = [
            ("Professional Athlete", 0.72),
            ("Coach / Instructor", 0.55),
            ("Content Creator", 0.88),
            ("Brand Ambassador", 0.45),
            ("Fitness / Wellness", 0.30),
        ]
        for name, score in pathways:
            bar = "█" * int(score * 20)
            st.markdown(f"{name}: `{score:.0%}` {bar}")

    st.markdown("")
    st.info("💡 **Boost Your Profile** — Add your social media handles to increase visibility to scouts and brands by up to 3x!")


def _render_brand_preview():
    """Brand-specific dashboard preview for landing page."""
    br_df = _make_brand_df()

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Athletes Available", f"{len(br_df)}", "Demo dataset")
    with m2:
        matched = int(len(br_df) * 0.19)
        st.metric("Matched This Month", f"{matched}", "↑ from ML model")
    with m3:
        avg_match = round(br_df["brand_match"].mean(), 2)
        st.metric("Avg Brand Match", f"{avg_match}", "Top quartile")
    with m4:
        interests = int(len(br_df) * 0.35)
        st.metric("Active Interests", f"{interests}", "Replied")

    st.markdown("")

    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        st.markdown("**🎯 Top Matching Athletes This Month**")
        top_br = br_df.sort_values("brand_match", ascending=False).head(8)
        st.dataframe(
            top_br[["name", "sport", "country", "age", "brand_match", "est_reach"]]
            .rename(columns={
                "name": "Name", "sport": "Sport", "country": "Country",
                "age": "Age", "brand_match": "Match %", "est_reach": "Est Reach",
            }).assign(Match=lambda x: (x["Match %"] * 100).round(1).astype(str) + "%"),
            use_container_width=True,
            hide_index=True,
        )
        st.caption("*Filtered by your brand's industry & target demographics*")

    with c2:
        st.markdown("**📈 Athlete Distribution by Sport**")
        sport_counts = br_df["sport"].value_counts().reset_index()
        sport_counts.columns = ["Sport", "Count"]
        fig2 = go.Figure(go.Pie(
            labels=sport_counts["Sport"],
            values=sport_counts["Count"],
            hole=0.4,
            marker_colors=px.colors.qualitative.Set2,
        ))
        fig2.update_layout(
            height=260, margin=dict(l=20, r=20, t=20, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("")
    st.success("🏢 **3 Athletes Match Your Brand** — View their full profiles to start a conversation.")


def _render_academy_preview():
    """Academy-specific dashboard preview for landing page."""
    ac_df = _make_academy_df()

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Total Athletes", f"{len(ac_df)}", "In network")
    with m2:
        pipeline = int((ac_df["rec_score"] >= 0.75).sum())
        st.metric("Pipeline Candidates", f"{pipeline}", "High Rec Score")
    with m3:
        active = int((ac_df["placement_status"] == "Active").sum())
        st.metric("Active Placements", f"{active}", "This year")
    with m4:
        scout_views = int(len(ac_df) * 21)
        st.metric("Scout Views", f"{scout_views}", f"↑ {int(len(ac_df) * 3.7)} this month")

    st.markdown("")

    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        st.markdown("**📋 Your Recruitment Pipeline**")
        top_ac = ac_df.sort_values("rec_score", ascending=False).head(10)
        st.dataframe(
            top_ac[["name", "sport", "country", "age", "rec_score", "placement_status"]]
            .rename(columns={
                "name": "Name", "sport": "Sport", "country": "Country",
                "age": "Age", "rec_score": "Rec Score", "placement_status": "Status",
            }),
            use_container_width=True,
            hide_index=True,
        )
        st.caption("*Sorted by Recommendation Score — highest potential first*")

    with c2:
        st.markdown("**🏫 Academy Performance Overview**")
        months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
        enrolled = [12, 18, 15, 22, 28, 31]
        placed = [3, 5, 4, 7, 9, 11]
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(
            name="Enrolled", x=months, y=enrolled,
            mode="lines+markers", line=dict(color="#4F8EF7", width=3), marker=dict(size=8),
        ))
        fig3.add_trace(go.Scatter(
            name="Placed", x=months, y=placed,
            mode="lines+markers", line=dict(color="#22C55E", width=3), marker=dict(size=8),
        ))
        fig3.update_layout(
            height=260, margin=dict(l=20, r=20, t=20, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig3, use_container_width=True)

    st.markdown("")
    st.info("🏫 **14 candidates match your academy** — Browse profiles to start recruiting today.")


# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.markdown("---")
st.sidebar.markdown("### 🔐 TalentVault")
st.sidebar.caption("*Where Talent Gets Discovered*")
st.sidebar.markdown("---")

if st.session_state.get("signup_complete"):
    st.sidebar.success(f"✅ Logged in\n`{st.session_state.get('test_email', '')}`")
    st.sidebar.page_link("pages/01_Dashboard.py", label="📊 Open My Dashboard")
    if st.sidebar.button("🚪 Sign Out", use_container_width=True):
        st.session_state.signup_complete = False
        st.session_state.test_email = None
        st.session_state.user_type = None
        st.session_state.session_token = None
        st.session_state.signup_step = 0
        st.session_state.signin_step = 0
        st.rerun()
else:
    if st.sidebar.button("✍️ Sign Up — It's Free!", use_container_width=True, type="primary"):
        st.session_state.signup_step = 1
        st.session_state.signin_step = 0
        st.session_state.signin_error = None
        st.rerun()
    if st.sidebar.button("🔑 Existing Customer — Sign In", use_container_width=True):
        st.session_state.signin_step = 1
        st.session_state.signup_step = 0
        st.session_state.signin_error = None
        st.rerun()
    st.sidebar.caption("Unlock your personalized dashboard after login.")

# ============================================================
# MAIN SIGNUP FLOW ROUTER
# ============================================================
def render_signup():
    # Handle sign-in flow (takes priority if active)
    if st.session_state.signin_step > 0:
        render_signin()
        return

    step = st.session_state.signup_step

    if step == 0:
        render_hero()
        st.markdown("")
        render_usp()
        st.markdown("")
        render_value_props()
        st.markdown("")
        render_stats()
        st.markdown("")
        render_testimonials()

    elif step == 1:
        render_hero()
        st.markdown("")
        st.markdown("---")
        render_signup_who()

    elif step == 10:
        render_hero()
        st.markdown("")
        st.markdown("---")
        ut = st.session_state.user_type
        if ut == "athlete":
            render_athlete_form()
        elif ut == "brand":
            render_brand_form()
        elif ut == "academy":
            render_academy_form()

    elif step == 20:
        render_success()


# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
fc1, fc2, fc3, fc4 = st.columns(4, gap="large")
with fc1:
    st.markdown("**🔐 TalentVault**")
    st.caption("*Where Talent Gets Discovered*")
with fc2:
    st.markdown("**Platform**")
    st.caption("For Athletes\nFor Brands\nFor Academies")
with fc3:
    st.markdown("**Company**")
    st.caption("About Us\nCareers\nPress")
with fc4:
    st.markdown("**Support**")
    st.caption("Help Center\nPrivacy Policy\nTerms of Service")

st.caption(
    "© 2026 TalentVault. All rights reserved. "
    "A B2B SaaS platform for ASEAN amateur sports talent discovery."
)

render_signup()
