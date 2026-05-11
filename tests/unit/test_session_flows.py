"""Unit tests for authentication module (src/dashboard/auth.py).

Tests bcrypt password verification, HMAC-SHA256 token generation/verification,
and sanitize_handle XSS prevention.
"""

import os
import sys
sys.path.insert(0, ".")

import pytest

# Set up test environment before importing auth
os.environ["AUTH_SECRET"] = "test-secret-key-minimum-32-bytes-long-for-testing"
os.environ["TEST_EMAIL_ATHLETE"] = "athlete@test.com"
os.environ["TEST_EMAIL_BRAND"] = "brand@test.com"
os.environ["TEST_EMAIL_ACADEMY"] = "academy@test.com"
os.environ["TEST_PASSWORD_HASH_ATHLETE"] = "$2b$12$Gq8jqKnJ/dSibftbwoATbuh4WRWBKu9HRKDRg3svW35w4gU642iPW"
os.environ["TEST_PASSWORD_HASH_BRAND"] = "$2b$12$s9eFoQ8m7weNL54/PGs3Ye7NPRhXDTXIhnYb11O4DH1lShPamy9Fa"
os.environ["TEST_PASSWORD_HASH_ACADEMY"] = "$2b$12$2xTbl.gjzXdauTePHVsvWu6UaEBNLgD8yIhnJ9ns0qwthd/RL29Ai"

from src.dashboard.auth import (
    _make_token,
    _verify_token,
    authenticate,
    _sanitize_handle,
    AuthError,
)


class TestMakeToken:
    """Tests for _make_token() HMAC-SHA256 token generation."""

    def test_token_is_base64_encoded_string(self):
        """_make_token returns a base64-encoded string."""
        token = _make_token("athlete@test.com")
        assert isinstance(token, str)
        assert len(token) > 0
        # Should be valid base64
        import base64
        base64.b64decode(token)

    def test_same_email_produces_same_token(self):
        """Same email always produces same HMAC token."""
        email = "athlete@test.com"
        token1 = _make_token(email)
        token2 = _make_token(email)
        assert token1 == token2

    def test_different_emails_produce_different_tokens(self):
        """Different emails produce different HMAC tokens."""
        token1 = _make_token("athlete@test.com")
        token2 = _make_token("brand@test.com")
        assert token1 != token2


class TestVerifyToken:
    """Tests for _verify_token() HMAC-SHA256 token verification."""

    def test_valid_token_returns_true(self):
        """Valid token for email returns True."""
        email = "athlete@test.com"
        token = _make_token(email)
        assert _verify_token(email, token) is True

    def test_invalid_token_returns_false(self):
        """Invalid token returns False."""
        assert _verify_token("athlete@test.com", "invalid-token") is False

    def test_wrong_email_returns_false(self):
        """Token generated for one email fails for another."""
        token = _make_token("athlete@test.com")
        assert _verify_token("brand@test.com", token) is False

    def test_tampered_token_detected(self):
        """Tampered token is detected via constant-time comparison."""
        token = _make_token("athlete@test.com")
        # Flip one character in the token
        tampered = token[:-1] + ("X" if token[-1] != "X" else "Y")
        assert _verify_token("athlete@test.com", tampered) is False


class TestAuthenticate:
    """Tests for authenticate() function with bcrypt."""

    def test_valid_athlete_credentials_succeed(self):
        """Valid athlete email+password returns True."""
        result = authenticate("athlete@test.com", "password123", "athlete")
        assert result is True

    def test_valid_brand_credentials_succeed(self):
        """Valid brand email+password returns True."""
        result = authenticate("brand@test.com", "password123", "brand")
        assert result is True

    def test_valid_academy_credentials_succeed(self):
        """Valid academy email+password returns True."""
        result = authenticate("academy@test.com", "password123", "academy")
        assert result is True

    def test_wrong_password_raises_auth_error(self):
        """Wrong password raises AuthError."""
        with pytest.raises(AuthError, match="Invalid email or password"):
            authenticate("athlete@test.com", "wrongpassword", "athlete")

    def test_wrong_email_raises_auth_error(self):
        """Email not in TEST_EMAIL_ raises AuthError."""
        with pytest.raises(AuthError, match="Invalid email or password"):
            authenticate("wrong@email.com", "password123", "athlete")

    def test_empty_email_raises_auth_error(self):
        """Empty email raises AuthError."""
        with pytest.raises(AuthError, match="Please fill in all fields"):
            authenticate("", "password123", "athlete")

    def test_empty_password_raises_auth_error(self):
        """Empty password raises AuthError."""
        with pytest.raises(AuthError, match="Please fill in all fields"):
            authenticate("athlete@test.com", "", "athlete")

    def test_invalid_user_type_raises(self):
        """Invalid user_type raises AuthError."""
        with pytest.raises(AuthError, match="Invalid account type"):
            authenticate("athlete@test.com", "password123", "invalid_type")


class TestSanitizeHandle:
    """Tests for _sanitize_handle() XSS prevention."""

    def test_normal_handle_unchanged(self):
        """Normal handles are returned unchanged."""
        assert _sanitize_handle("@username") == "@username"
        assert _sanitize_handle("my_channel") == "my_channel"
        assert _sanitize_handle("user.name") == "user.name"

    def test_angle_brackets_removed(self):
        """<> brackets are stripped to prevent HTML injection."""
        assert _sanitize_handle("<script>alert(1)</script>") == "scriptalert(1)/script"
        assert _sanitize_handle("@user<bad>") == "@userbad"

    def test_ampersand_removed(self):
        """& character is stripped."""
        assert _sanitize_handle("user&name") == "usename"
        assert _sanitize_handle("A & B") == "A  B"

    def test_quotes_removed(self):
        """Quoted characters are stripped."""
        assert _sanitize_handle('user"name') == "userna"
        assert _sanitize_handle("user'name") == "userna"
        assert _sanitize_handle('user"name') == "userna"

    def test_backslash_removed(self):
        """Backslash is stripped."""
        assert _sanitize_handle("user\\name") == "userna"
        assert _sanitize_handle("path\\to\\file") == "pathtofile"

    def test_slash_removed(self):
        """Forward slash is stripped."""
        assert _sanitize_handle("user/name") == "userna"

    def test_empty_handle_returns_empty(self):
        """Empty handle returns empty string."""
        assert _sanitize_handle("") == ""
        assert _sanitize_handle(None) == ""

    def test_preserves_valid_characters(self):
        """Valid social handle characters are preserved."""
        assert _sanitize_handle("@john_doe.123") == "@john_doe.123"
        assert _sanitize_handle("user_name") == "user_name"
