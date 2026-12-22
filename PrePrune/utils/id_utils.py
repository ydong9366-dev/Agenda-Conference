from __future__ import annotations

import uuid


def random_short_id(length: int = 4) -> str:
    return uuid.uuid4().hex[:length]
