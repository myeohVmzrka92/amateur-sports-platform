"""Playwright E2E test configuration.

Requires: playwright>=1.40.0, pytest-playwright>=0.4.0
Install browsers: playwright install chromium --with-deps

Run with: pytest tests/e2e/ -v -m e2e
"""

import pytest
from playwright.sync_api import sync_playwright, Browser, Page


@pytest.fixture(scope="session")
def browser():
    """Headless Chromium browser for E2E tests."""
    with sync_playwright() as p:
        yield p.chromium.launch(headless=True)


@pytest.fixture
def page(browser: Browser):
    """New browser page for each test."""
    context = browser.new_context()
    page = context.new_page()
    yield page
    context.close()


@pytest.fixture
def app_url():
    """URL of the running Streamlit app."""
    return "http://localhost:8502"
