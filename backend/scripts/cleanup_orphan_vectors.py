#!/usr/bin/env python3
"""清理 Chroma 中 MySQL 已不存在的孤儿向量。"""

import asyncio
import json
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from services.maintenance.orphan_vectors import cleanup_orphan_vectors  # noqa: E402


async def main() -> None:
    result = await cleanup_orphan_vectors()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
