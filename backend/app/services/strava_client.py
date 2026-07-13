"""Strava API client with rate-limit handling."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from typing import Any

import httpx

from backend.app.config import Settings, get_settings


class StravaAPIError(Exception):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class StravaClient:
    def __init__(self, access_token: str, settings: Settings | None = None):
        self.access_token = access_token
        self.settings = settings or get_settings()
        self._client = httpx.AsyncClient(
            base_url=self.settings.strava_api_base,
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=30.0,
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
        retries: int = 3,
    ) -> Any:
        for attempt in range(retries):
            response = await self._client.request(method, path, params=params, json=json)
            if response.status_code == 429:
                retry_after = int(response.headers.get("Retry-After", "60"))
                await asyncio.sleep(min(retry_after, 120))
                continue
            if response.status_code >= 400:
                raise StravaAPIError(response.text, response.status_code)
            if response.status_code == 204:
                return None
            return response.json()
        raise StravaAPIError("Rate limit exceeded after retries", 429)

    async def get_athlete(self) -> dict[str, Any]:
        return await self._request("GET", "/athlete")

    async def list_activities(
        self,
        *,
        page: int = 1,
        per_page: int = 200,
        after: int | None = None,
        before: int | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"page": page, "per_page": per_page}
        if after is not None:
            params["after"] = after
        if before is not None:
            params["before"] = before
        result = await self._request("GET", "/athlete/activities", params=params)
        return result or []

    async def get_activity(self, activity_id: int) -> dict[str, Any]:
        return await self._request("GET", f"/activities/{activity_id}")

    async def update_activity_name(self, activity_id: int, name: str) -> dict[str, Any]:
        return await self._request("PUT", f"/activities/{activity_id}", json={"name": name})


async def exchange_code_for_tokens(code: str, settings: Settings | None = None) -> dict[str, Any]:
    settings = settings or get_settings()
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            settings.strava_token_url,
            data={
                "client_id": settings.strava_client_id,
                "client_secret": settings.strava_client_secret,
                "code": code,
                "grant_type": "authorization_code",
            },
        )
        if response.status_code >= 400:
            raise StravaAPIError(response.text, response.status_code)
        return response.json()


async def refresh_access_token(refresh_token: str, settings: Settings | None = None) -> dict[str, Any]:
    settings = settings or get_settings()
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            settings.strava_token_url,
            data={
                "client_id": settings.strava_client_id,
                "client_secret": settings.strava_client_secret,
                "refresh_token": refresh_token,
                "grant_type": "refresh_token",
            },
        )
        if response.status_code >= 400:
            raise StravaAPIError(response.text, response.status_code)
        return response.json()


def token_expires_at(expires_at: int) -> datetime:
    return datetime.utcfromtimestamp(expires_at)


def is_token_expiring(expires_at: datetime, buffer: timedelta = timedelta(minutes=5)) -> bool:
    return datetime.utcnow() >= expires_at - buffer
