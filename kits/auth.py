"""Lightweight Optional Auth Kit (Demo Login / Role Switcher for Portal MVPs).

Provides clean HMAC-signed session tokens with pre-seeded demo roles (Admin / Analyst)
without requiring external auth servers or blocking rapid judge evaluation.
"""
from __future__ import annotations

import hashlib
import hmac
import os
from typing import Dict, Optional

SECRET_KEY = os.getenv("MVP_AUTH_SECRET", "technoverse-5-local-demo-key")

DEMO_USERS: Dict[str, Dict[str, str]] = {
    "admin": {"password": "admin123", "role": "Admin", "display_name": "Operations Lead"},
    "analyst": {"password": "analyst123", "role": "Analyst", "display_name": "ML Analyst"},
}


def verify_credentials(username: str, password: str) -> Optional[Dict[str, str]]:
    user = DEMO_USERS.get(username.strip().lower())
    if not user or user["password"] != password:
        return None
    token = hmac.new(SECRET_KEY.encode(), f"{username}:{user['role']}".encode(), hashlib.sha256).hexdigest()[:24]
    return {
        "username": username.strip().lower(),
        "role": user["role"],
        "display_name": user["display_name"],
        "token": token,
    }
