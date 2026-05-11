"""TalentVault — Athlete Scouting Dashboard.

Academy-facing dashboard. Loads instantly with synthetic demo data,
then runs real ML pipeline in background thread. Dashboard refreshes
automatically when ML results are ready.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import threading

from src.dashboard.auth import _verify_token, _sanitize_handle

st.set_page_config(
    page_title="TalentVault Dashboard",
    page_icon="🔐",
    layout="wide",
)


# ============================================================
# AUTH GUARD
# ============================================================
def _require_auth():
    """Verify user is authenticated via HMAC token before rendering dashboard.

    If signup_complete flag is set but token is missing or invalid,
    immediately redirect to landing page. Prevents session state manipulation.
    """
    if not st.session_state.get("signup_complete"):
        st.switch_page("app.py")
    email = st.session_state.get("test_email", "")
    token = st.session_state.get("session_token", "")
    if not email or not token or not _verify_token(email, token):
        # Clear session and redirect on invalid token
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.switch_page("app.py")


# ============================================================
# FAST SYNTHETIC DATA (loads instantly, no ML)
# ============================================================
def _make_synthetic_master(n: int = 200, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic master_df with cluster labels + pathway scores.
    Used for instant dashboard display while real ML runs in background.
    """
    np.random.seed(seed)
    sports = ["Football", "Athletics", "Swimming", "Badminton", "Basketball", "Volleyball"]
    countries = ["Indonesia", "Thailand", "Malaysia", "Philippines", "Vietnam", "Singapore"]
    clusters = ["Competitive Athletes", "Social Media Active", "Coaching-Focused",
                "Brand-Ready", "Emerging Talent"]
    first = ["Ravi", "Siti", "Jiranai", "Linh", "Ahmad", "Dian", "Kavin", "Nadira",
              "Hakim", "Fatin", "Budi", "Mei", "Arjun", "Wati", "Sarun", "Laila",
              "Fikri", "Nont", "Rina", "Arya"]
    last = ["K.", "M.", "T.", "P.", "F.", "S.", "C.", "B.", "R.", "H.", "W.", "L.",
            "N.", "G.", "S.", "I.", "M.", "H.", "A.", "Y."]

    names = [f"{np.random.choice(first)} {np.random.choice(last)}" for _ in range(n)]
    rows = []
    for i in range(n):
        rows.append({
            "athlete_id": f"ATH{i+1:03d}",
            "name": names[i],
            "sport": np.random.choice(sports),
            "country": np.random.choice(countries),
            "age": np.random.randint(15, 29),
            "cluster_label": np.random.choice(clusters),
            "professional_athlete_prob": round(np.random.uniform(0.1, 0.95), 4),
            "coach_instructor_prob": round(np.random.uniform(0.05, 0.80), 4),
            "content_creator_prob": round(np.random.uniform(0.1, 0.90), 4),
            "brand_ambassador_prob": round(np.random.uniform(0.05, 0.85), 4),
            "fitness_wellness_prob": round(np.random.uniform(0.05, 0.75), 4),
            "confidence_tier": np.random.choice(["High", "Medium", "Low"], p=[0.3, 0.5, 0.2]),
            "recommendation_score": round(np.random.uniform(0.4, 0.95), 4),
            "silhouette_score": round(np.random.uniform(0.3, 0.8), 4),
            "follower_count": int(np.random.lognormal(9, 1.5)),
            "engagement_rate": round(np.random.uniform(0.02, 0.15), 4),
        })
    return pd.DataFrame(rows)


# ============================================================
# DATA INITIALISATION (instant — no ML blocking)
# ============================================================
def _init_data():
    """Load data immediately. Kick off real ML pipeline in background."""
    if "master_df" not in st.session_state:
        # Instant synthetic data for immediate display
        st.session_state.master_df = _make_synthetic_master(n=200, seed=42)
        st.session_state.trained_models = None
        st.session_state.ml_ready = False
        st.session_state.ml_progress = "Starting..."
        st.session_state.ml_complete = False

        # Kick off real ML in background thread
        thread = threading.Thread(target=_run_ml_background, daemon=True)
        thread.start()


def _run_ml_background():
    """Real ML pipeline — runs in background, stores results in session_state."""
    try:
        import sys
        sys.path.insert(0, ".")

        from src.dashboard.ml_pipeline import run_ml_pipeline

        st.session_state.ml_progress = "Loading athlete data..."
        result = run_ml_pipeline(n=200, seed=42)

        st.session_state.ml_progress = "Done!"
        st.session_state.master_df = result["master_df"]
        st.session_state.trained_models = result["trained_models"]
        st.session_state.ml_ready = True
        st.session_state.ml_complete = True
    except Exception as e:
        st.session_state.ml_progress = f"Error: {e}"
        st.session_state.ml_ready = True
        st.session_state.ml_complete = True


# ============================================================
# AUTH CHECK + LOAD DATA (no ML blocking)
# ============================================================
_require_auth()
_init_data()
master_df = st.session_state.master_df
ml_ready = st.session_state.get("ml_ready", False)
ml_complete = st.session_state.get("ml_complete", False)
ml_progress = st.session_state.get("ml_progress", "...")

SPORTS = sorted(master_df["sport"].unique())
COUNTRIES = sorted(master_df["country"].unique())


# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.title("🔐 TalentVault")
st.sidebar.caption("Athlete Scouting Dashboard")
st.sidebar.markdown("---")

# ML status indicator — no st.rerun() here; Streamlit reruns naturally
# on user interaction. Background thread updates session_state and
# the next natural rerun picks up the completed results.
if not ml_complete:
    st.sidebar.info(f"🔄 ML Training: {ml_progress}")
    st.sidebar.caption("Dashboard showing demo data while models train...")
else:
    st.sidebar.success("✅ ML Models Ready")

st.sidebar.markdown("---")
st.sidebar.page_link("app.py", label="← Back to Landing Page")

user_type = st.session_state.get("user_type")

# Navigation differs by user type — athletes see only Dashboard
if user_type == "athlete":
    nav_options = ["Dashboard"]
else:
    nav_options = ["Dashboard", "Athlete Explorer", "ML Insights"]

page = st.sidebar.radio("Navigate", nav_options)

st.sidebar.markdown("---")
st.sidebar.subheader("Filters")
filter_sport = st.sidebar.selectbox("Sport", ["All"] + SPORTS)
filter_country = st.sidebar.selectbox("Country", ["All"] + COUNTRIES)
filter_age = st.sidebar.slider("Age Range", 15, 29, (15, 29))
filter_score = st.sidebar.slider("Min Recommendation Score", 0.0, 1.0, 0.0, 0.01)

# Apply filters
filtered = master_df.copy()
if filter_sport != "All":
    filtered = filtered[filtered["sport"] == filter_sport]
if filter_country != "All":
    filtered = filtered[filtered["country"] == filter_country]
filtered = filtered[
    (filtered["age"] >= filter_age[0]) & (filtered["age"] <= filter_age[1])
]

# ============================================================
# SIDEBAR: My Plan & Upgrade
# ============================================================
PLAN_INFO = {
    "athlete": {
        "free": {"name": "Free", "price": "$0/mo", "features": ["Basic profile", "Social media links", "Career pathway predictions", "Limited scout visibility"]},
        "pro":  {"name": "Pro",  "price": "$19/mo", "features": ["Everything in Free", "Priority scout visibility", "Brand interest alerts", "Social analytics dashboard", "Verified badge"]},
        "elite":{"name": "Elite","price": "$49/mo", "features": ["Everything in Pro", "Direct brand messaging", "Sponsorship deal inbox", "Exclusive tournament invites", "AI coaching tips"]},
    },
    "brand": {
        "free": {"name": "Free", "price": "$0/mo", "features": ["5 athlete matches/mo", "Basic filtering", "TalentVault branding"]},
        "pro":  {"name": "Pro",  "price": "$79/mo", "features": ["50 athlete matches/mo", "Advanced filtering", "Brand match scoring", "Scout network access", "Analytics dashboard"]},
        "elite":{"name": "Elite","price": "$199/mo", "features": ["Unlimited matches", "API access", "Dedicated account manager", "Custom report export", "White-label options"]},
    },
    "academy": {
        "free": {"name": "Free", "price": "$0/mo", "features": ["5 pipeline candidates/mo", "Basic athlete search", "Platform branding"]},
        "pro":  {"name": "Pro",  "price": "$99/mo", "features": ["50 pipeline candidates/mo", "Advanced filtering", "Placement tracking", "Scout network", "Program showcase page"]},
        "elite":{"name": "Elite","price": "$299/mo", "features": ["Unlimited candidates", "API access", "Custom recruitment funnels", "White-label portal", "Dedicated success manager"]},
    },
}

DEFAULT_PLAN = "free"

def _render_my_plan():
    ut = user_type or "athlete"
    plans = PLAN_INFO.get(ut, PLAN_INFO["athlete"])

    # Get current plan from session state (default to free for demo)
    current = st.session_state.get("current_plan", {}).get(ut, DEFAULT_PLAN)
    current_info = plans.get(current, plans[DEFAULT_PLAN])

    st.sidebar.markdown("---")
    st.sidebar.subheader("💳 My Plan")

    # Current plan badge
    if current == "elite":
        st.sidebar.success(f"🏆 {current_info['name']} — {current_info['price']}")
    elif current == "pro":
        st.sidebar.info(f"⭐ {current_info['name']} — {current_info['price']}")
    else:
        st.sidebar.warning(f"Free Plan — {current_info['price']}")

    # Expand to show plans
    with st.sidebar.expander("View All Plans & Upgrade"):
        for plan_key, info in plans.items():
            is_current = (plan_key == current)
            badge = "✅ " if is_current else "  "
            if plan_key == "elite":
                st.markdown(f"{badge}**{info['name']}** — {info['price']} 🏆")
            elif plan_key == "pro":
                st.markdown(f"{badge}**{info['name']}** — {info['price']} ⭐")
            else:
                st.markdown(f"{badge}**{info['name']}** — {info['price']}")

            for feat in info["features"]:
                st.caption(f"   • {feat}")

            if not is_current:
                if st.button(f"Upgrade to {info['name']}", key=f"upgrade_{ut}_{plan_key}", use_container_width=True):
                    # In production: redirect to payment flow. For demo: just update session.
                    st.session_state.setdefault("current_plan", {})[ut] = plan_key
                    st.sidebar.rerun()
            st.markdown("")

_render_my_plan()

# ============================================================
# HELPER: Athlete Card
# ============================================================
def _render_athlete_card(athlete: pd.Series):
    sport_icons = {
        "Football": "⚽", "Athletics": "🏃", "Swimming": "🏊",
        "Badminton": "🏸", "Basketball": "🏀", "Volleyball": "🏐",
    }
    icon = sport_icons.get(athlete["sport"], "🎯")
    pathway = athlete.get("cluster_label", "Unknown")
    top_score = max(
        athlete.get("professional_athlete_prob", 0),
        athlete.get("coach_instructor_prob", 0),
        athlete.get("content_creator_prob", 0),
        athlete.get("brand_ambassador_prob", 0),
        athlete.get("fitness_wellness_prob", 0),
    )
    conf = athlete.get("confidence_tier", "Low")
    conf_color = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}.get(conf, "")

    with st.container():
        st.markdown(f"### {icon} {athlete['name']}")
        st.caption(f"{athlete['sport']} · {athlete['country']} · Age {athlete['age']}")
        st.markdown(f"**Segment:** {pathway}")
        st.markdown(f"**Top Pathway Score:** {top_score:.0%} {conf_color}")
        st.markdown(f"**Rec Score:** {athlete.get('recommendation_score', 0):.0%}")
        st.markdown("---")


def _render_athlete_detail(athlete: pd.Series):
    sport_icons = {
        "Football": "⚽", "Athletics": "🏃", "Swimming": "🏊",
        "Badminton": "🏸", "Basketball": "🏀", "Volleyball": "🏐",
    }
    icon = sport_icons.get(athlete["sport"], "🎯")
    pathways = [
        ("Professional Athlete", athlete.get("professional_athlete_prob", 0)),
        ("Coach / Instructor", athlete.get("coach_instructor_prob", 0)),
        ("Content Creator", athlete.get("content_creator_prob", 0)),
        ("Brand Ambassador", athlete.get("brand_ambassador_prob", 0)),
        ("Fitness / Wellness", athlete.get("fitness_wellness_prob", 0)),
    ]
    top = max(pathways, key=lambda x: x[1])

    col1, col2 = st.columns([1, 2])
    with col1:
        st.metric("Sport", athlete["sport"])
        st.metric("Country", athlete["country"])
        st.metric("Age", athlete["age"])
        st.metric("Segment", athlete.get("cluster_label", "—"))
    with col2:
        st.markdown(f"#### Pathway Scores for {athlete['name']}")
        for name, score in sorted(pathways, key=lambda x: -x[1]):
            bar = "█" * int(score * 20)
            st.markdown(f"{name}: `{score:.0%}` {bar}")
        st.markdown(f"**Top Pathway:** {top[0]} at {top[1]:.0%}")


# ============================================================
# PAGE: Dashboard
# ============================================================
if page == "Dashboard":
    user_type = st.session_state.get("user_type")

    if user_type == "athlete":
        # ========== ATHLETE DASHBOARD ==========
        st.title("🏃 My Athlete Dashboard")
        if not ml_complete:
            st.info("🔄 Running ML models — showing preview data.")
        st.caption(f"Showing your personal metrics")

        # Own profile card (first athlete in the dataset as "you")
        you_athlete = master_df.iloc[0]

        col1, col2, col3 = st.columns(3)
        profile_views = int(you_athlete.get("follower_count", 0) / 1000 + 50)
        brand_interests = max(1, int(you_athlete.get("brand_ambassador_prob", 0) * 10))
        with col1:
            st.metric("Your Performance Score", f"{you_athlete.get('recommendation_score', 0.84):.0%}", "Top 18%")
        with col2:
            st.metric("Profile Views", f"{profile_views}", f"↑ {profile_views // 7} this week")
        with col3:
            st.metric("Brand Interests", f"{brand_interests}", "Active")

        st.markdown("---")

        # Social media prompt
        st.info("💡 **Boost Your Profile** — Add your social media handles to increase visibility to scouts and brands by up to 3x!")
        ig = st.text_input("🔗 Instagram Handle", placeholder="@your_username", key="ig_handle")
        tt = st.text_input("🔗 TikTok Handle", placeholder="@your_tiktok", key="tiktok_handle")
        yt = st.text_input("🔗 YouTube Channel", placeholder="youtube.com/@yourchannel", key="yt_handle")
        if st.button("Save Social Links", type="primary"):
            # Sanitize handles before storing to prevent XSS
            ig_clean = _sanitize_handle(ig)
            tt_clean = _sanitize_handle(tt)
            yt_clean = _sanitize_handle(yt)
            st.session_state.ig_handle = ig_clean
            st.session_state.tt_handle = tt_clean
            st.session_state.yt_handle = yt_clean
            st.success("✅ Social links saved! Your profile is now more visible to scouts.")

        st.markdown("---")

        # Career pathway predictions for THIS athlete
        st.subheader("🎯 Your Career Pathway Predictions")
        pathways = [
            ("Professional Athlete", you_athlete.get("professional_athlete_prob", 0.72)),
            ("Coach / Instructor", you_athlete.get("coach_instructor_prob", 0.55)),
            ("Content Creator", you_athlete.get("content_creator_prob", 0.88)),
            ("Brand Ambassador", you_athlete.get("brand_ambassador_prob", 0.45)),
            ("Fitness / Wellness", you_athlete.get("fitness_wellness_prob", 0.30)),
        ]
        for name, score in sorted(pathways, key=lambda x: -x[1]):
            bar = "█" * int(score * 20)
            st.markdown(f"**{name}:** `{score:.0%}` {bar}")

        st.markdown("---")

        # Athlete Explorer hidden for athletes — they only see themselves
        st.subheader("📊 How You Compare")
        categories = ["Speed", "Endurance", "Technique", "Teamwork", "Mental"]
        you_vals = [78, 85, 72, 68, 81]
        top_avg = [88, 90, 85, 82, 79]
        fig = go.Figure()
        fig.add_trace(go.Bar(name="You", x=categories, y=you_vals, marker_color="#4F8EF7", width=0.35))
        fig.add_trace(go.Bar(name="Top Athletes Avg", x=categories, y=top_avg, marker_color="#AAAAAA", width=0.35))
        fig.update_layout(
            barmode="group", height=260,
            margin=dict(l=20, r=20, t=20, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        fig.update_yaxes(range=[0, 100])
        st.plotly_chart(fig, use_container_width=True)

    elif user_type == "brand":
        # ========== BRAND DASHBOARD ==========
        st.title("🏢 Brand Scouting Dashboard")
        if not ml_complete:
            st.info("🔄 Running ML models — showing preview data. Results update automatically.")
        st.caption(f"{len(filtered)} athletes match your filters")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Athletes Available", len(filtered), "ASEAN-wide")
        col2.metric("Matched This Month", "38", "↑ 12 vs last")
        col3.metric("Avg Brand Match", "0.71", "Top quartile")
        col4.metric("Active Interests", "7", "Replied")

        st.markdown("---")

        # Top recommended athletes for brand
        top_recs = filtered.sort_values("recommendation_score", ascending=False).head(12)
        if len(top_recs) > 0:
            st.subheader("🎯 Top Matching Athletes")
            cols_per_row = 3
            for i in range(0, len(top_recs), cols_per_row):
                cols = st.columns(cols_per_row)
                for j, col in enumerate(cols):
                    if i + j < len(top_recs):
                        with col:
                            _render_athlete_card(top_recs.iloc[i + j])
        else:
            st.info("No athletes match your filters.")

        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Athletes by Sport")
            sport_counts = filtered["sport"].value_counts()
            fig = px.bar(x=sport_counts.index, y=sport_counts.values,
                         labels={"x": "Sport", "y": "Count"})
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.subheader("Athletes by Country")
            country_counts = filtered["country"].value_counts()
            fig = px.pie(values=country_counts.values, names=country_counts.index)
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Athlete Segments")
        cluster_counts = filtered["cluster_label"].value_counts()
        fig = px.bar(x=cluster_counts.index, y=cluster_counts.values,
                     labels={"x": "Segment", "y": "Athletes"},
                     color=cluster_counts.values, color_continuous_scale="Blues")
        st.plotly_chart(fig, use_container_width=True)

    elif user_type == "academy":
        # ========== ACADEMY DASHBOARD ==========
        st.title("🏫 Academy Dashboard")
        if not ml_complete:
            st.info("🔄 Running ML models — showing preview data. Results update automatically.")
        st.caption(f"{len(filtered)} athletes match your filters")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Athletes", len(filtered), "In network")
        col2.metric("Pipeline Candidates", "14", "High Rec Score")
        col3.metric("Active Placements", "6", "This year")
        col4.metric("Scout Views", "312", "↑ 55 this month")

        st.markdown("---")

        # Recruitment pipeline
        top_recs = filtered.sort_values("recommendation_score", ascending=False).head(12)
        if len(top_recs) > 0:
            st.subheader("📋 Recruitment Pipeline")
            cols_per_row = 3
            for i in range(0, len(top_recs), cols_per_row):
                cols = st.columns(cols_per_row)
                for j, col in enumerate(cols):
                    if i + j < len(top_recs):
                        with col:
                            _render_athlete_card(top_recs.iloc[i + j])
        else:
            st.info("No athletes match your filters.")

        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Athletes by Sport")
            sport_counts = filtered["sport"].value_counts()
            fig = px.bar(x=sport_counts.index, y=sport_counts.values,
                         labels={"x": "Sport", "y": "Count"})
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.subheader("Athletes by Country")
            country_counts = filtered["country"].value_counts()
            fig = px.pie(values=country_counts.values, names=country_counts.index)
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Athlete Segments")
        cluster_counts = filtered["cluster_label"].value_counts()
        fig = px.bar(x=cluster_counts.index, y=cluster_counts.values,
                     labels={"x": "Segment", "y": "Athletes"},
                     color=cluster_counts.values, color_continuous_scale="Blues")
        st.plotly_chart(fig, use_container_width=True)

    else:
        # ========== DEFAULT / GENERIC DASHBOARD (logged-in but no user_type) ==========
        st.title("📊 Dashboard")
        if not ml_complete:
            st.info("🔄 Running ML models — showing preview data.")
        st.caption(f"{len(filtered)} athletes in network")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Athletes", len(filtered))
        col2.metric("Sports", filtered["sport"].nunique())
        col3.metric("Countries", filtered["country"].nunique())
        col4.metric("Avg Age", f"{filtered['age'].mean():.1f}")

        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Athletes by Sport")
            sport_counts = filtered["sport"].value_counts()
            fig = px.bar(x=sport_counts.index, y=sport_counts.values,
                         labels={"x": "Sport", "y": "Count"})
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.subheader("Athletes by Country")
            country_counts = filtered["country"].value_counts()
            fig = px.pie(values=country_counts.values, names=country_counts.index)
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Athlete Segments")
        cluster_counts = filtered["cluster_label"].value_counts()
        fig = px.bar(x=cluster_counts.index, y=cluster_counts.values,
                     labels={"x": "Segment", "y": "Athletes"},
                     color=cluster_counts.values, color_continuous_scale="Blues")
        st.plotly_chart(fig, use_container_width=True)


# ============================================================
# PAGE: Athlete Explorer
# ============================================================
elif page == "Athlete Explorer":
    st.title("Athlete Explorer")
    if not ml_complete:
        st.info("🔄 ML training in progress — showing preview data.")
    st.caption("Browse and evaluate individual athletes")

    display_cols = [
        "name", "sport", "country", "age", "cluster_label",
        "professional_athlete_prob", "coach_instructor_prob",
        "content_creator_prob", "brand_ambassador_prob",
        "fitness_wellness_prob", "confidence_tier",
    ]
    display_df = filtered[display_cols].copy()
    display_df.columns = [
        "Name", "Sport", "Country", "Age", "Segment",
        "Pro Athlete", "Coach", "Creator", "Ambassador", "Fitness",
        "Confidence",
    ]
    for col_name in ["Pro Athlete", "Coach", "Creator", "Ambassador", "Fitness"]:
        display_df[col_name] = display_df[col_name].apply(
            lambda x: f"{x:.0%}" if pd.notna(x) else "—"
        )
    st.dataframe(display_df, use_container_width=True, height=400)

    st.markdown("---")
    st.subheader("Athlete Detail")
    athlete_names = filtered["name"].tolist()
    selected_name = st.selectbox("Select an athlete", athlete_names)
    if selected_name:
        athlete = filtered[filtered["name"] == selected_name].iloc[0]
        _render_athlete_detail(athlete)


# ============================================================
# PAGE: ML Insights
# ============================================================
elif page == "ML Insights":
    st.title("ML Pipeline Insights")
    if not ml_complete:
        st.info("🔄 ML training in progress — some metrics may update shortly.")
    st.caption("Model performance and feature importance")

    trained_models = st.session_state.get("trained_models")
    clustered_df = st.session_state.get("master_df")

    if trained_models is None or clustered_df is None:
        st.warning("ML models not yet ready. Check back in a moment.")
    else:
        from src.agents.clustering import get_clustering_metrics
        cluster_metrics = get_clustering_metrics(clustered_df)

        col1, col2 = st.columns(2)
        col1.metric("Number of Clusters", cluster_metrics["n_clusters"])
        col2.metric("Mean Silhouette Score", cluster_metrics["mean_silhouette"])

        st.markdown("**Cluster Sizes:**")
        for label, count in cluster_metrics["cluster_sizes"].items():
            st.write(f"- {label}: {count} athletes")

        st.markdown("---")
        st.subheader("XGBoost Classification Performance")
        from src.agents.classification import get_model_metrics
        model_metrics = get_model_metrics(trained_models)

        metrics_data = []
        for pathway, data in model_metrics.items():
            metrics_data.append({"Pathway": pathway, "Mean F1 Score": data["mean_f1"]})
        metrics_df = pd.DataFrame(metrics_data)

        fig = px.bar(metrics_df, x="Pathway", y="Mean F1 Score",
                     title="5-Fold CV F1 Scores by Career Pathway",
                     color="Mean F1 Score", color_continuous_scale="RdYlGn",
                     range_color=[0, 1])
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(metrics_df, use_container_width=True)

        st.markdown("---")
        st.subheader("Top Features per Pathway")
        selected_pathway_col = st.selectbox(
            "Select pathway",
            ["professional_athlete", "coach_instructor", "content_creator",
             "brand_ambassador", "fitness_wellness"],
            format_func=lambda x: {
                "professional_athlete": "Professional Athlete",
                "coach_instructor": "Coach / Instructor",
                "content_creator": "Content Creator",
                "brand_ambassador": "Brand Ambassador",
                "fitness_wellness": "Fitness / Wellness Entrepreneur",
            }[x],
        )
        model = trained_models[selected_pathway_col]["model"]
        from src.agents.feature_engineering import FEATURE_COLUMNS
        from src.utils.shap_translator import translate_feature
        importance = model.feature_importances_
        feat_imp = sorted(zip(FEATURE_COLUMNS, importance), key=lambda x: -x[1])[:10]
        fig = px.bar(
            x=[translate_feature(f) for f, _ in feat_imp],
            y=[imp for _, imp in feat_imp],
            labels={"x": "Feature", "y": "Importance"},
            title=f"Top 10 Features for {trained_models[selected_pathway_col]['display_name']}",
        )
        st.plotly_chart(fig, use_container_width=True)

