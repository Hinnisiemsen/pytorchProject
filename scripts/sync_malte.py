#!/usr/bin/env python3
"""CLI to sync Malte's training account activities from Strava."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.db import SessionLocal, init_db
from backend.app.services.sync import sync_training_account


async def main() -> None:
    init_db()
    db = SessionLocal()
    try:
        result = await sync_training_account(db)
        print(f"Sync complete: {result}")
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        db.close()


if __name__ == "__main__":
    asyncio.run(main())
