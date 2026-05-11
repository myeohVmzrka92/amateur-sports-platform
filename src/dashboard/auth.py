"""Authentication module for TalentVault.

Implements bcrypt password verification and HMAC-SHA256 session tokens
for Streamlit session state authentication.

Production note: This is demo-grade auth for a course project. Real deployments
need proper server-side sessions, HTTPS, and user management.
"""

import os
import re
import time
import hmac
import base64
import hashlib
from typing import Optional

import bcrypt
from dotenv import load_dotenv

# Load .env from the project root (where app.py lives)
_env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), ".env")
load_dotenv(_env_path)


class AuthError(Exception):
    """Authentication failed."""


def _get_secret() -> bytes:
    secret = os.environ.get("AUTH_SECRET", "")
    if not secret:
        raise RuntimeError("AUTH_SECRET not set in .env")
    if len(secret) < 32:
        raise RuntimeError("AUTH_SECRET must be at least 32 bytes")
    return secret.encode()


def _make_token(email: str) -> str:
    """Generate HMAC-SHA256 token for email."""
    secret = _get_secret()
    token_bytes = hmac.new(secret, email.encode(), hashlib.sha256).digest()
    return base64.b64encode(token_bytes).decode()


def _verify_token(email: str, token: str) -> bool:
    """Verify HMAC-SHA256 token for email using constant-time comparison."""
    secret = _get_secret()
    expected_bytes = hmac.new(secret, email.encode(), hashlib.sha256).digest()
    expected_token = base64.b64encode(expected_bytes).decode()
    return hmac.compare_digest(token, expected_token)


def authenticate(email: str, password: str, user_type: str) -> bool:
    """Authenticate user with email and password.

    Looks up password hash from environment variables based on user_type.
    Uses bcrypt.checkpw for verification with 3-second delay on failure.

    Args:
        email: User's email address
        password: User's plain-text password
        user_type: One of 'athlete', 'brand', 'academy'

    Returns:
        True if authentication successful

    Raises:
        AuthError: If credentials are invalid
    """
    if not email or not password:
        raise AuthError("Please fill in all fields.")

    # Map user_type to environment variable name
    env_map = {
        "athlete": "TEST_PASSWORD_HASH_ATHLETE",
        "brand": "TEST_PASSWORD_HASH_BRAND",
        "academy": "TEST_PASSWORD_HASH_ACADEMY",
    }
    email_map = {
        "athlete": "TEST_EMAIL_ATHLETE",
        "brand": "TEST_EMAIL_BRAND",
        "academy": "TEST_EMAIL_ACADEMY",
    }

    hash_var = env_map.get(user_type)
    email_var = email_map.get(user_type)

    if not hash_var or not email_var:
        raise AuthError("Invalid account type.")

    stored_hash = os.environ.get(hash_var, "")
    expected_email = os.environ.get(email_var, "").lower()

    if not stored_hash:
        raise RuntimeError(f"{hash_var} not set in .env")

    # Check email matches
    if email.lower() != expected_email:
        # 3-second delay to deter brute force
        time.sleep(3)
        raise AuthError("Invalid email or password.")

    # Check password against bcrypt hash
    try:
        password_bytes = password.encode()
        hash_bytes = stored_hash.encode()
        if not bcrypt.checkpw(password_bytes, hash_bytes):
            time.sleep(3)
            raise AuthError("Invalid email or password.")
    except Exception:
        time.sleep(3)
        raise AuthError("Invalid email or password.")

    return True


def _sanitize_handle(handle: str) -> str:
    """Sanitize social media handle to prevent XSS.

    Removes characters that could be used in injection attacks:
    < > & " ' \\ /

    Args:
        handle: Raw handle input from user

    Returns:
        Sanitized handle safe for display
    """
    if not handle:
        return ""
    # Remove dangerous characters
    return re.sub(r'[<>&"\'\\/]', '', handle)
