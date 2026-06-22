"""API-key authentication via the `X-API-Key` header."""

from __future__ import annotations

from fastapi import Header, HTTPException, status

from ..config import settings


async def require_api_key(x_api_key: str | None = Header(default=None)) -> str:
    valid = settings.api_key_set
    if not valid:
        # Misconfiguration: refuse rather than silently allowing everyone.
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "No API keys configured")
    if x_api_key not in valid:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid API key (set the X-API-Key header).",
        )
    return x_api_key
