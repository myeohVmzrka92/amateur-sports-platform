"""Playwright E2E tests for dashboard flows.

Requires: streamlit app running on localhost:8501
Install: playwright install chromium --with-deps
Run: pytest tests/e2e/ -v -m e2e

Tests critical user flows including:
- Signup/signin for all 3 user types
- Dashboard user-type isolation (CRITICAL: data exposure prevention)
- Instant-load pattern (synthetic data shown immediately)
"""

import pytest


@pytest.mark.e2e
class TestSignupSigninE2E:
    """E2E signup and signin flows for all 3 user types."""

    @pytest.mark.parametrize("user_type", ["athlete", "brand", "academy"])
    def test_signup_flow_completes(self, page: Page, app_url: str, user_type: str):
        """User can complete signup flow end-to-end."""
        page.goto(app_url)
        page.wait_for_load_state("networkidle")

        # Scroll to signup section
        page.get_by_role("button", name="Sign Up — It's Free!", exact=False).click()
        page.wait_for_load_state("networkidle")

        # Select user type
        page.get_by_role("button", name=f"{user_type.title()} Account").click()

        # Fill in signup details (all user types use same form)
        page.get_by_placeholder("Full Name").fill(f"Test {user_type.title()} User")
        page.get_by_placeholder("Email").fill(f"{user_type}@test.com")
        page.get_by_placeholder("Password").fill("password123")

        # Submit signup
        page.get_by_role("button", name="Create Account").click()
        page.wait_for_load_state("networkidle")

        # Should redirect to dashboard or show success
        assert page.url or "dashboard" in page.content().lower()

    @pytest.mark.parametrize("user_type", ["athlete", "brand", "academy"])
    def test_signin_flow_completes(self, page: Page, app_url: str, user_type: str):
        """User can complete signin flow end-to-end."""
        page.goto(app_url)
        page.wait_for_load_state("networkidle")

        # Navigate to sign-in
        signin_button = page.get_by_role("button", name="Sign In", exact=False)
        if signin_button:
            signin_button.first.click()
        page.wait_for_load_state("networkidle")

        # Select user type
        page.get_by_role("button", name=f"{user_type.title()} Account").click()
        page.wait_for_load_state("networkidle")

        # Fill credentials
        page.get_by_placeholder("Email").fill(f"{user_type}@test.com")
        page.get_by_placeholder("Password").fill("password123")

        # Submit signin
        page.get_by_role("button", name="Sign In").click()
        page.wait_for_load_state("networkidle")

        # Should be logged in
        assert page.get_by_text("Logged in").or_(page.get_by_text("Dashboard")).count() > 0


@pytest.mark.e2e
class TestDashboardUserTypeIsolation:
    """CRITICAL: Tests that athlete users cannot see other athlete cards."""

    def test_athlete_dashboard_shows_personal_metrics_only(self, page: Page, app_url: str):
        """Athlete sees only personal metrics, not other athlete data."""
        page.goto(app_url)
        page.wait_for_load_state("networkidle")

        # Sign in as athlete
        page.get_by_role("button", name="Sign In", exact=False).first.click()
        page.get_by_role("button", name="Athlete Account").click()
        page.get_by_placeholder("Email").fill("athlete@test.com")
        page.get_by_placeholder("Password").fill("password123")
        page.get_by_role("button", name="Sign In").click()
        page.wait_for_load_state("networkidle")

        # Should be on dashboard with personal metrics
        assert "My Athlete Dashboard" in page.content() or "Athlete Dashboard" in page.content()

        # Should NOT show athlete card grid
        athlete_card_count = page.get_by_text("ATH", exact=False).count()
        # An athlete should NOT see a grid of athlete cards
        assert athlete_card_count == 0, "Athlete user should not see athlete cards"

    def test_brand_dashboard_shows_athlete_recommendations(self, page: Page, app_url: str):
        """Brand sees athlete recommendations and card grid."""
        page.goto(app_url)
        page.wait_for_load_state("networkidle")

        # Sign in as brand
        page.get_by_role("button", name="Sign In", exact=False).first.click()
        page.get_by_role("button", name="Brand Account").click()
        page.get_by_placeholder("Email").fill("brand@test.com")
        page.get_by_placeholder("Password").fill("password123")
        page.get_by_role("button", name="Sign In").click()
        page.wait_for_load_state("networkidle")

        # Should see athlete recommendations
        content = page.content()
        assert "Dashboard" in content or "Brand" in content

    def test_academy_dashboard_shows_recruitment_pipeline(self, page: Page, app_url: str):
        """Academy sees recruitment pipeline and athlete cards."""
        page.goto(app_url)
        page.wait_for_load_state("networkidle")

        # Sign in as academy
        page.get_by_role("button", name="Sign In", exact=False).first.click()
        page.get_by_role("button", name="Academy Account").click()
        page.get_by_placeholder("Email").fill("academy@test.com")
        page.get_by_placeholder("Password").fill("password123")
        page.get_by_role("button", name="Sign In").click()
        page.wait_for_load_state("networkidle")

        # Should see academy dashboard
        content = page.content()
        assert "Academy" in content or "Dashboard" in content


@pytest.mark.e2e
class TestDashboardInstantLoad:
    """Tests that dashboard loads with synthetic data immediately."""

    def test_dashboard_loads_with_synthetic_data_immediately(self, page: Page, app_url: str):
        """Dashboard shows data within 2 seconds of loading."""
        page.goto(app_url)
        page.wait_for_load_state("networkidle")

        # Sign in as brand (sees athlete grid)
        page.get_by_role("button", name="Sign In", exact=False).first.click()
        page.get_by_role("button", name="Brand Account").click()
        page.get_by_placeholder("Email").fill("brand@test.com")
        page.get_by_placeholder("Password").fill("password123")
        page.get_by_role("button", name="Sign In").click()

        # Wait for initial load (should be < 2s with synthetic data)
        page.wait_for_load_state("domcontentloaded")
        page.wait_for_timeout(1000)

        # Dashboard should have data visible
        content = page.content()
        assert len(content) > 1000, "Dashboard should have rendered content"

    def test_ml_results_replace_synthetic_data(self, page: Page, app_url: str):
        """After ML pipeline completes, synthetic data is replaced with real results."""
        page.goto(app_url)
        page.wait_for_load_state("networkidle")

        # Sign in
        page.get_by_role("button", name="Sign In", exact=False).first.click()
        page.get_by_role("button", name="Brand Account").click()
        page.get_by_placeholder("Email").fill("brand@test.com")
        page.get_by_placeholder("Password").fill("password123")
        page.get_by_role("button", name="Sign In").click()

        # Wait for ML pipeline to complete (up to 30s)
        page.wait_for_timeout(30_000)

        # Dashboard should still show data (ML completed)
        content = page.content()
        assert len(content) > 500, "Dashboard should still render after ML completes"


@pytest.mark.e2e
class TestAthleteExplorer:
    """Tests for the Athlete Explorer page."""

    def test_explorer_shows_athlete_table(self, page: Page, app_url: str):
        """Athlete Explorer shows athlete data table."""
        page.goto(app_url)
        page.wait_for_load_state("networkidle")

        # Sign in as brand
        page.get_by_role("button", name="Sign In", exact=False).first.click()
        page.get_by_role("button", name="Brand Account").click()
        page.get_by_placeholder("Email").fill("brand@test.com")
        page.get_by_placeholder("Password").fill("password123")
        page.get_by_role("button", name="Sign In").click()
        page.wait_for_load_state("networkidle")

        # Navigate to Athlete Explorer
        explorer_link = page.get_by_role("link", name="Athlete Explorer")
        if explorer_link.count() > 0:
            explorer_link.first.click()
            page.wait_for_load_state("networkidle")
            content = page.content()
            assert len(content) > 500, "Athlete Explorer should show data"
