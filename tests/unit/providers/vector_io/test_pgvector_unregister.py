# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from ogx.providers.remote.vector_io.pgvector.config import PGVectorVectorIOConfig
from ogx.providers.remote.vector_io.pgvector.pgvector import PGVectorVectorIOAdapter

STORE_ID = "vs_12ab-34cd"


@pytest.fixture
def adapter():
    adapter = PGVectorVectorIOAdapter(PGVectorVectorIOConfig(password="made-up"), inference_api=MagicMock())
    adapter.kvstore = AsyncMock()
    adapter.conn = AsyncMock()

    @asynccontextmanager
    async def acquire():
        yield adapter.conn

    adapter._ensure_pool = AsyncMock(return_value=SimpleNamespace(acquire=acquire))
    return adapter


@pytest.mark.parametrize("cached", [True, False])
async def test_table_is_dropped_whichever_server_made_the_store(adapter, cached):
    if cached:
        adapter.cache[STORE_ID] = MagicMock()

    await adapter.unregister_vector_store(STORE_ID)

    statements = [call.args[0] for call in adapter.conn.execute.await_args_list]
    assert statements[0] == 'DROP TABLE IF EXISTS "vs_vs_12ab_34cd"'
    assert STORE_ID not in adapter.cache
    adapter.kvstore.delete.assert_awaited_once()


async def test_failed_drop_keeps_the_registration_and_is_raised(adapter):
    adapter.conn.execute.side_effect = RuntimeError("lock timeout")

    with pytest.raises(RuntimeError, match="lock timeout"):
        await adapter.unregister_vector_store(STORE_ID)

    adapter.kvstore.delete.assert_not_awaited()
