# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import asyncio
import json
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import inspect

from ogx.core.access_control.access_control import default_policy
from ogx.core.access_control.datatypes import Action
from ogx.core.datatypes import TenancyConfig, TenancyMode
from ogx.core.storage.datatypes import SqliteKVStoreConfig
from ogx.core.storage.kvstore.sqlite.sqlite import SqliteKVStoreImpl
from ogx.core.storage.sqlstore.authorized_sqlstore import AuthorizedSqlStore, set_default_tenancy_config
from ogx.core.storage.sqlstore.sqlalchemy_sqlstore import SqlAlchemySqlStoreImpl
from ogx.core.storage.sqlstore.sqlstore import SqliteSqlStoreConfig
from ogx.providers.utils.memory.openai_vector_store_mixin import (
    LAST_ACTIVE_RESOLUTION_SECONDS,
    OPENAI_VECTOR_STORES_FILE_BATCHES_PREFIX,
    OPENAI_VECTOR_STORES_FILES_CONTENTS_PREFIX,
    OPENAI_VECTOR_STORES_FILES_PREFIX,
    OPENAI_VECTOR_STORES_PREFIX,
    OPENAI_VECTOR_STORES_SQL_MIGRATION_KEY,
    TABLE_VECTOR_STORE_FILE_CONTENTS,
    TABLE_VECTOR_STORE_FILES,
    TABLE_VECTOR_STORE_USE,
    TABLE_VECTOR_STORES,
    USE_RECORDING_GAP_SECONDS,
    OpenAIVectorStoreMixin,
)
from ogx_api import (
    OpenAICreateVectorStoreRequestWithExtraBody,
    OpenAISearchVectorStoreRequest,
    OpenAIUpdateVectorStoreRequest,
    VectorStoreChunkingStrategyAuto,
    VectorStoreFileObject,
    VectorStoreNotFoundError,
)
from ogx_api.vector_io.models import Chunk, ChunkMetadata, OpenAIAttachFileRequest, VectorStoreExpirationAfter


def _make_store_info():
    """Build a minimal in-memory vector store dict matching the mixin's expectations."""
    return {
        "file_ids": [],
        "file_counts": {"total": 0, "completed": 0, "cancelled": 0, "failed": 0, "in_progress": 0},
        "metadata": {},
    }


def _make_full_store_info(store_id: str, name: str) -> dict:
    return {
        "id": store_id,
        "object": "vector_store",
        "created_at": 1,
        "name": name,
        "usage_bytes": 0,
        "file_counts": {"total": 0, "completed": 0, "cancelled": 0, "failed": 0, "in_progress": 0},
        "status": "completed",
        "expires_after": None,
        "expires_at": None,
        "last_active_at": 1,
        "metadata": {},
        "file_ids": [],
    }


class MockVectorStoreMixin(OpenAIVectorStoreMixin):
    """Mock implementation of OpenAIVectorStoreMixin for testing."""

    def __init__(self, inference_api, files_api, kvstore=None, file_processor_api=None, metadata_store=None):
        super().__init__(
            inference_api=inference_api,
            files_api=files_api,
            kvstore=kvstore,
            file_processor_api=file_processor_api,
            metadata_store=metadata_store,
        )

    async def register_vector_store(self, vector_store):
        pass

    async def unregister_vector_store(self, vector_store_id):
        pass

    async def insert_chunks(self, request):
        pass

    async def query_chunks(self, request):
        pass

    async def delete_chunks(self, request):
        pass


class TestOpenAIVectorStoreMixin:
    """Unit tests for OpenAIVectorStoreMixin."""

    @pytest.fixture
    def mock_files_api(self):
        mock = AsyncMock()
        mock.openai_retrieve_file = AsyncMock()
        mock.openai_retrieve_file.return_value = MagicMock(filename="test.pdf")
        return mock

    @pytest.fixture
    def mock_inference_api(self):
        return AsyncMock()

    @pytest.fixture
    def mock_kvstore(self):
        kv = AsyncMock()
        kv.set = AsyncMock()
        kv.get = AsyncMock(return_value=None)
        return kv

    async def test_missing_file_processor_api_returns_failed_status(
        self, mock_inference_api, mock_files_api, mock_kvstore
    ):
        """Test that missing file_processor_api marks the file as failed with a clear error."""
        mixin = MockVectorStoreMixin(
            inference_api=mock_inference_api,
            files_api=mock_files_api,
            kvstore=mock_kvstore,
            file_processor_api=None,
        )

        vector_store_id = "test_vector_store"
        file_id = "test_file_id"
        mixin.openai_vector_stores[vector_store_id] = _make_store_info()

        result = await mixin.openai_attach_file_to_vector_store(
            vector_store_id=vector_store_id,
            request=OpenAIAttachFileRequest(
                file_id=file_id,
                chunking_strategy=VectorStoreChunkingStrategyAuto(),
            ),
        )

        assert result.status == "failed"
        assert result.last_error is not None
        assert "FileProcessor API is required" in result.last_error.message

    async def test_file_processor_api_configured_succeeds(self, mock_inference_api, mock_files_api, mock_kvstore):
        """Test that with file_processor_api configured, processing proceeds past the check."""
        mock_file_processor_api = AsyncMock()
        mock_file_processor_api.process_file = AsyncMock()
        mock_file_processor_api.process_file.return_value = MagicMock(chunks=[], metadata={"processor": "pypdf"})

        mixin = MockVectorStoreMixin(
            inference_api=mock_inference_api,
            files_api=mock_files_api,
            kvstore=mock_kvstore,
            file_processor_api=mock_file_processor_api,
        )

        vector_store_id = "test_vector_store"
        file_id = "test_file_id"
        mixin.openai_vector_stores[vector_store_id] = _make_store_info()

        result = await mixin.openai_attach_file_to_vector_store(
            vector_store_id=vector_store_id,
            request=OpenAIAttachFileRequest(
                file_id=file_id,
                chunking_strategy=VectorStoreChunkingStrategyAuto(),
            ),
        )

        # Should not fail with the file_processor_api error
        if result.last_error:
            assert "FileProcessor API is required" not in result.last_error.message

    async def test_file_processor_options_are_forwarded(self, mock_inference_api, mock_files_api, mock_kvstore):
        mock_file_processor_api = AsyncMock()
        mock_file_processor_api.process_file.return_value = MagicMock(chunks=[], metadata={})
        mixin = MockVectorStoreMixin(
            inference_api=mock_inference_api,
            files_api=mock_files_api,
            kvstore=mock_kvstore,
            file_processor_api=mock_file_processor_api,
        )
        vector_store_id = "test_vector_store"
        file_id = "test_file_id"
        options = {"use_markdown_tables": True}
        mixin.openai_vector_stores[vector_store_id] = _make_store_info()

        await mixin.openai_attach_file_to_vector_store(
            vector_store_id=vector_store_id,
            request=OpenAIAttachFileRequest(file_id=file_id, options=options),
        )

        process_request = mock_file_processor_api.process_file.await_args.args[0]
        assert process_request.file_id == file_id
        assert process_request.options == options
        assert isinstance(process_request.chunking_strategy, VectorStoreChunkingStrategyAuto)

    async def test_usage_bytes_reflects_indexed_content(self, mock_inference_api, mock_files_api, tmp_path):
        """usage_bytes must be computed from the indexed chunks, not left at its 0 default (#6542)."""
        kvstore = SqliteKVStoreImpl(SqliteKVStoreConfig(db_path=str(tmp_path / "kv.db")))
        await kvstore.initialize()
        text = "hello world"
        mock_file_processor_api = AsyncMock()
        mock_file_processor_api.process_file.return_value = MagicMock(
            chunks=[Chunk(content=text, chunk_id="c1", chunk_metadata=ChunkMetadata())],
            metadata={},
        )
        mock_inference_api.openai_embeddings.return_value = MagicMock(data=[MagicMock(embedding=[0.1, 0.2])])

        mixin = MockVectorStoreMixin(
            inference_api=mock_inference_api,
            files_api=mock_files_api,
            kvstore=kvstore,
            file_processor_api=mock_file_processor_api,
        )
        vector_store_id = "test_vector_store"
        store_info = _make_store_info()
        store_info["metadata"] = {"embedding_model": "ollama/nomic-embed-text", "embedding_dimension": "2"}
        mixin.openai_vector_stores[vector_store_id] = store_info

        result = await mixin.openai_attach_file_to_vector_store(
            vector_store_id=vector_store_id,
            request=OpenAIAttachFileRequest(
                file_id="test_file_id", chunking_strategy=VectorStoreChunkingStrategyAuto()
            ),
        )

        expected_bytes = len(text.encode("utf-8"))
        assert result.status == "completed"
        assert result.usage_bytes == expected_bytes
        assert mixin.openai_vector_stores[vector_store_id]["usage_bytes"] == expected_bytes

    @pytest.mark.parametrize(
        "failing_step",
        [
            pytest.param("openai_embeddings", id="embeddings_request_fails"),
            pytest.param("insert_chunks", id="insert_chunks_fails"),
        ],
    )
    async def test_failed_attach_does_not_add_to_usage_bytes(
        self, mock_inference_api, mock_files_api, mock_kvstore, failing_step
    ):
        """A failed embed or insert must leave usage_bytes at 0 on the file and not inflate
        the store's usage total -- per OpenAI semantics, usage_bytes counts content that was
        actually indexed, not attempted input (#6542, #6551)."""
        mock_file_processor_api = AsyncMock()
        mock_file_processor_api.process_file.return_value = MagicMock(
            chunks=[Chunk(content="hello world", chunk_id="c1", chunk_metadata=ChunkMetadata())],
            metadata={},
        )
        mock_inference_api.openai_embeddings.return_value = MagicMock(data=[MagicMock(embedding=[0.1, 0.2])])

        mixin = MockVectorStoreMixin(
            inference_api=mock_inference_api,
            files_api=mock_files_api,
            kvstore=mock_kvstore,
            file_processor_api=mock_file_processor_api,
        )
        if failing_step == "openai_embeddings":
            mock_inference_api.openai_embeddings.side_effect = RuntimeError("embeddings failed")
        else:
            mixin.insert_chunks = AsyncMock(side_effect=RuntimeError("insert failed"))

        vector_store_id = "test_vector_store"
        store_info = _make_store_info()
        store_info["metadata"] = {"embedding_model": "ollama/nomic-embed-text", "embedding_dimension": "2"}
        mixin.openai_vector_stores[vector_store_id] = store_info

        result = await mixin.openai_attach_file_to_vector_store(
            vector_store_id=vector_store_id,
            request=OpenAIAttachFileRequest(
                file_id="test_file_id", chunking_strategy=VectorStoreChunkingStrategyAuto()
            ),
        )

        assert result.status == "failed"
        assert result.usage_bytes == 0
        assert mixin.openai_vector_stores[vector_store_id]["usage_bytes"] == 0

    def _make_attach_mixin(self, mock_inference_api, mock_files_api, mock_kvstore, num_chunks):
        mock_file_processor_api = AsyncMock()
        mock_file_processor_api.process_file.return_value = MagicMock(
            chunks=[
                Chunk(content=f"chunk {i}", chunk_id=f"c{i}", chunk_metadata=ChunkMetadata()) for i in range(num_chunks)
            ],
            metadata={},
        )
        mock_inference_api.openai_embeddings.side_effect = _fake_embeddings
        mixin = MockVectorStoreMixin(
            inference_api=mock_inference_api,
            files_api=mock_files_api,
            kvstore=mock_kvstore,
            file_processor_api=mock_file_processor_api,
        )
        mixin.insert_chunks = AsyncMock()
        store_info = _make_store_info()
        store_info["metadata"] = {"embedding_model": "ollama/nomic-embed-text", "embedding_dimension": "1"}
        mixin.openai_vector_stores["test_vector_store"] = store_info
        return mixin

    async def _attach(self, mixin):
        return await mixin.openai_attach_file_to_vector_store(
            vector_store_id="test_vector_store",
            request=OpenAIAttachFileRequest(
                file_id="test_file_id", chunking_strategy=VectorStoreChunkingStrategyAuto()
            ),
        )

    async def test_attach_embeds_large_file_in_batches(self, mock_inference_api, mock_files_api, mock_kvstore):
        """A file with more chunks than one embeddings request accepts (2048) is embedded in
        batches, in order, and every chunk is inserted with its own embedding."""
        num_chunks = 2049
        mixin = self._make_attach_mixin(mock_inference_api, mock_files_api, mock_kvstore, num_chunks)

        result = await self._attach(mixin)

        assert result.status == "completed", result.last_error
        batch_size = mixin.vector_stores_config.file_ingestion_params.embedding_batch_size
        calls = mock_inference_api.openai_embeddings.await_args_list
        assert len(calls) == (num_chunks + batch_size - 1) // batch_size
        assert all(len(call.args[0].input) <= batch_size for call in calls)
        assert [text for call in calls for text in call.args[0].input] == [f"chunk {i}" for i in range(num_chunks)]
        inserted = mixin.insert_chunks.await_args.args[0].chunks
        assert [c.chunk_id for c in inserted] == [f"c{i}" for i in range(num_chunks)]
        assert [c.embedding for c in inserted] == [[float(i)] for i in range(num_chunks)]

    async def test_attach_uses_configured_embedding_batch_size(self, mock_inference_api, mock_files_api, mock_kvstore):
        mixin = self._make_attach_mixin(mock_inference_api, mock_files_api, mock_kvstore, num_chunks=5)
        mixin.vector_stores_config.file_ingestion_params.embedding_batch_size = 2

        result = await self._attach(mixin)

        assert result.status == "completed", result.last_error
        calls = mock_inference_api.openai_embeddings.await_args_list
        assert [call.args[0].input for call in calls] == [["chunk 0", "chunk 1"], ["chunk 2", "chunk 3"], ["chunk 4"]]
        assert len(mixin.insert_chunks.await_args.args[0].chunks) == 5

    async def test_attach_small_file_makes_one_embeddings_call(self, mock_inference_api, mock_files_api, mock_kvstore):
        mixin = self._make_attach_mixin(mock_inference_api, mock_files_api, mock_kvstore, num_chunks=3)

        result = await self._attach(mixin)

        assert result.status == "completed", result.last_error
        mock_inference_api.openai_embeddings.assert_awaited_once()
        assert mock_inference_api.openai_embeddings.await_args.args[0].input == ["chunk 0", "chunk 1", "chunk 2"]

    async def test_attach_failed_batch_inserts_nothing(self, mock_inference_api, mock_files_api, mock_kvstore):
        """If any batch fails, no chunk is inserted, so the file is not left half indexed."""
        mixin = self._make_attach_mixin(mock_inference_api, mock_files_api, mock_kvstore, num_chunks=5)
        mixin.vector_stores_config.file_ingestion_params.embedding_batch_size = 2
        mock_inference_api.openai_embeddings.side_effect = [
            _fake_embeddings(MagicMock(input=["chunk 0", "chunk 1"])),
            RuntimeError("Failed to embed batch"),
        ]

        result = await self._attach(mixin)

        assert result.status == "failed"
        assert result.last_error.code == "server_error"
        assert result.usage_bytes == 0
        assert mock_inference_api.openai_embeddings.await_count == 2
        mixin.insert_chunks.assert_not_awaited()


def _fake_embeddings(params):
    """Embed "chunk <i>" as [i] so tests can check each chunk got its own embedding."""
    return MagicMock(data=[MagicMock(embedding=[float(text.removeprefix("chunk "))]) for text in params.input])


class TestKVStoreToSQLMigration:
    """Tests for automatic KVStore-to-SQL migration during initialization."""

    def _make_kvstore(self, data: dict[str, str]) -> AsyncMock:
        """Build a mock KVStore populated with the given key-value pairs."""
        kv = AsyncMock()

        async def _set(key: str, value: str, expiration=None) -> None:
            data[key] = value

        kv.set = AsyncMock(side_effect=_set)
        kv.get = AsyncMock(side_effect=lambda key: data.get(key))

        def _values_in_range(start: str, end: str) -> list[str]:
            return [v for k, v in sorted(data.items()) if start <= k < end]

        def _keys_in_range(start: str, end: str) -> list[str]:
            return [k for k in sorted(data.keys()) if start <= k < end]

        kv.values_in_range = AsyncMock(side_effect=_values_in_range)
        kv.keys_in_range = AsyncMock(side_effect=_keys_in_range)
        return kv

    def _make_sql_store(self, existing_rows: list | None = None) -> AsyncMock:
        """Build a mock SqlStore backing the AuthorizedSqlStore."""
        sql = AsyncMock()
        fetch_result = MagicMock()
        fetch_result.data = existing_rows or []
        sql.fetch_all = AsyncMock(return_value=fetch_result)
        sql.upsert = AsyncMock()
        return sql

    def _make_metadata_store(self, sql_store: AsyncMock) -> MagicMock:
        """Build a mock AuthorizedSqlStore wrapping the given SqlStore."""
        meta = MagicMock()
        meta.sql_store = sql_store
        meta.create_table = AsyncMock()
        meta.fetch_all = AsyncMock(return_value=MagicMock(data=[]))
        return meta

    async def test_migration_copies_stores_from_kvstore_to_sql(self):
        store_info = {"id": "vs_abc", "name": "test", "status": "completed"}
        kv_data = {f"{OPENAI_VECTOR_STORES_PREFIX}vs_abc": json.dumps(store_info)}

        kvstore = self._make_kvstore(kv_data)
        sql_store = self._make_sql_store()
        metadata_store = self._make_metadata_store(sql_store)

        mixin = MockVectorStoreMixin(
            inference_api=AsyncMock(),
            files_api=AsyncMock(),
            kvstore=kvstore,
            metadata_store=metadata_store,
        )
        mixin.metadata_store = metadata_store

        await mixin._migrate_kvstore_to_sql()

        sql_store.upsert.assert_any_call(
            table="vector_stores",
            data={
                "id": "vs_abc",
                "store_data": store_info,
                "owner_principal": "",
                "access_attributes": None,
            },
            conflict_columns=["id"],
            update_columns=["store_data"],
        )

    async def test_migration_stamps_single_tenant_on_raw_sql_rows(self):
        set_default_tenancy_config(TenancyConfig(mode=TenancyMode.SINGLE, default_tenant_id="default-tenant"))
        try:
            store_info = {"id": "vs_abc", "name": "test", "status": "completed"}
            kv_data = {f"{OPENAI_VECTOR_STORES_PREFIX}vs_abc": json.dumps(store_info)}

            kvstore = self._make_kvstore(kv_data)
            sql_store = self._make_sql_store()
            metadata_store = self._make_metadata_store(sql_store)

            mixin = MockVectorStoreMixin(
                inference_api=AsyncMock(),
                files_api=AsyncMock(),
                kvstore=kvstore,
                metadata_store=metadata_store,
            )
            mixin.metadata_store = metadata_store

            await mixin._migrate_kvstore_to_sql()

            sql_store.upsert.assert_any_call(
                table="vector_stores",
                data={
                    "id": "vs_abc",
                    "store_data": store_info,
                    "owner_principal": "",
                    "access_attributes": None,
                    "tenant_id": "default-tenant",
                },
                conflict_columns=["id"],
                update_columns=["store_data", "tenant_id"],
            )
        finally:
            set_default_tenancy_config(TenancyConfig())

    async def test_migration_requires_default_tenant_for_multi_tenancy(self):
        set_default_tenancy_config(TenancyConfig(mode=TenancyMode.MULTI))
        try:
            kvstore = self._make_kvstore({f"{OPENAI_VECTOR_STORES_PREFIX}vs_abc": json.dumps({"id": "vs_abc"})})
            sql_store = self._make_sql_store()
            metadata_store = self._make_metadata_store(sql_store)

            mixin = MockVectorStoreMixin(
                inference_api=AsyncMock(),
                files_api=AsyncMock(),
                kvstore=kvstore,
                metadata_store=metadata_store,
            )
            mixin.metadata_store = metadata_store

            with pytest.raises(ValueError, match="Failed to migrate vector store metadata"):
                await mixin._migrate_kvstore_to_sql()
            sql_store.upsert.assert_not_called()
        finally:
            set_default_tenancy_config(TenancyConfig())

    async def test_migration_skipped_when_migration_marker_exists(self):
        kvstore = self._make_kvstore(
            {
                f"{OPENAI_VECTOR_STORES_PREFIX}vs_abc": json.dumps({"id": "vs_abc"}),
                OPENAI_VECTOR_STORES_SQL_MIGRATION_KEY: "1",
            }
        )
        sql_store = self._make_sql_store()
        metadata_store = self._make_metadata_store(sql_store)

        mixin = MockVectorStoreMixin(
            inference_api=AsyncMock(),
            files_api=AsyncMock(),
            kvstore=kvstore,
            metadata_store=metadata_store,
        )
        mixin.metadata_store = metadata_store

        await mixin._migrate_kvstore_to_sql()

        sql_store.upsert.assert_not_called()

    async def test_migration_skipped_when_kvstore_is_empty(self):
        kvstore = self._make_kvstore({})
        sql_store = self._make_sql_store()
        metadata_store = self._make_metadata_store(sql_store)

        mixin = MockVectorStoreMixin(
            inference_api=AsyncMock(),
            files_api=AsyncMock(),
            kvstore=kvstore,
            metadata_store=metadata_store,
        )
        mixin.metadata_store = metadata_store

        await mixin._migrate_kvstore_to_sql()

        sql_store.upsert.assert_not_called()
        kvstore.set.assert_any_call(key=OPENAI_VECTOR_STORES_SQL_MIGRATION_KEY, value="1")

    async def test_migration_copies_files_and_chunks(self):
        store_info = {"id": "vs_1", "name": "s", "status": "completed"}
        file_info = {"id": "file_a", "status": "completed"}
        chunk_0 = {"content": "hello"}
        chunk_1 = {"content": "world"}

        kv_data = {
            f"{OPENAI_VECTOR_STORES_PREFIX}vs_1": json.dumps(store_info),
            f"{OPENAI_VECTOR_STORES_FILES_PREFIX}vs_1:file_a": json.dumps(file_info),
            f"{OPENAI_VECTOR_STORES_FILES_CONTENTS_PREFIX}vs_1:file_a:0": json.dumps(chunk_0),
            f"{OPENAI_VECTOR_STORES_FILES_CONTENTS_PREFIX}vs_1:file_a:1": json.dumps(chunk_1),
        }

        kvstore = self._make_kvstore(kv_data)
        sql_store = self._make_sql_store()
        metadata_store = self._make_metadata_store(sql_store)

        mixin = MockVectorStoreMixin(
            inference_api=AsyncMock(),
            files_api=AsyncMock(),
            kvstore=kvstore,
            metadata_store=metadata_store,
        )
        mixin.metadata_store = metadata_store

        await mixin._migrate_kvstore_to_sql()

        assert sql_store.upsert.call_count == 4  # 1 store + 1 file + 2 chunks

        sql_store.upsert.assert_any_call(
            table="vector_store_files",
            data={
                "id": "vs_1:file_a",
                "store_id": "vs_1",
                "file_id": "file_a",
                "file_data": file_info,
                "owner_principal": "",
                "access_attributes": None,
            },
            conflict_columns=["id"],
            update_columns=["store_id", "file_id", "file_data"],
        )

    async def test_migration_copies_batches(self):
        store_info = {"id": "vs_1", "name": "s", "status": "completed"}
        batch_info = {"id": "batch_1", "vector_store_id": "vs_1", "expires_at": 99}

        kv_data = {
            f"{OPENAI_VECTOR_STORES_PREFIX}vs_1": json.dumps(store_info),
            f"{OPENAI_VECTOR_STORES_FILE_BATCHES_PREFIX}batch_1": json.dumps(batch_info),
        }

        kvstore = self._make_kvstore(kv_data)
        sql_store = self._make_sql_store()
        metadata_store = self._make_metadata_store(sql_store)

        mixin = MockVectorStoreMixin(
            inference_api=AsyncMock(),
            files_api=AsyncMock(),
            kvstore=kvstore,
            metadata_store=metadata_store,
        )
        mixin.metadata_store = metadata_store

        await mixin._migrate_kvstore_to_sql()

        sql_store.upsert.assert_any_call(
            table="vector_store_file_batches",
            data={
                "id": "batch_1",
                "store_id": "vs_1",
                "batch_data": batch_info,
                "expires_at": 99,
                "owner_principal": "",
                "access_attributes": None,
            },
            conflict_columns=["id"],
            update_columns=["store_id", "batch_data", "expires_at"],
        )


class TestMetadataStoreEnforcement:
    """Tests for mandatory metadata_store when access control policies are active."""

    async def test_initialize_raises_when_policy_set_but_no_metadata_store(self):
        mixin = MockVectorStoreMixin(
            inference_api=AsyncMock(),
            files_api=AsyncMock(),
            kvstore=AsyncMock(),
        )
        mixin._policy = [MagicMock()]

        with pytest.raises(ValueError, match="metadata_store is required"):
            await mixin.initialize_openai_vector_stores()

    async def test_initialize_raises_when_multi_tenancy_set_but_no_metadata_store(self):
        set_default_tenancy_config(TenancyConfig(mode=TenancyMode.MULTI))
        try:
            mixin = MockVectorStoreMixin(
                inference_api=AsyncMock(),
                files_api=AsyncMock(),
                kvstore=AsyncMock(),
            )
            mixin._policy = []

            with pytest.raises(ValueError, match="tenancy mode is 'multi'"):
                await mixin.initialize_openai_vector_stores()
        finally:
            set_default_tenancy_config(TenancyConfig())

    async def test_initialize_succeeds_when_no_policy(self):
        kvstore = AsyncMock()
        kvstore.values_in_range = AsyncMock(return_value=[])

        mixin = MockVectorStoreMixin(
            inference_api=AsyncMock(),
            files_api=AsyncMock(),
            kvstore=kvstore,
        )
        mixin._policy = []

        await mixin.initialize_openai_vector_stores()

    async def test_openai_vector_store_api_uses_authorized_metadata_store(self):
        allowed = _make_full_store_info("vs_allowed", "allowed")
        hidden = _make_full_store_info("vs_hidden", "hidden")

        metadata_store = MagicMock()
        metadata_store.fetch_all = AsyncMock(return_value=MagicMock(data=[{"store_data": allowed}]))

        async def _fetch_one(table, where, action=Action.READ):
            if where["id"] == "vs_allowed":
                return {"store_data": allowed}
            return None

        metadata_store.fetch_one = AsyncMock(side_effect=_fetch_one)
        metadata_store.update = AsyncMock()
        metadata_store.delete = AsyncMock()

        mixin = MockVectorStoreMixin(
            inference_api=AsyncMock(),
            files_api=AsyncMock(),
            metadata_store=metadata_store,
        )
        mixin.openai_vector_stores = {
            "vs_allowed": allowed,
            "vs_hidden": hidden,
        }

        listed = await mixin.openai_list_vector_stores()
        assert [store.id for store in listed.data] == ["vs_allowed"]

        retrieved = await mixin.openai_retrieve_vector_store("vs_allowed")
        assert retrieved.id == "vs_allowed"

        with pytest.raises(VectorStoreNotFoundError):
            await mixin.openai_retrieve_vector_store("vs_hidden")
        with pytest.raises(VectorStoreNotFoundError):
            await mixin.openai_update_vector_store("vs_hidden", OpenAIUpdateVectorStoreRequest(name="blocked"))
        with pytest.raises(VectorStoreNotFoundError):
            await mixin.openai_delete_vector_store("vs_hidden")

        assert "vs_hidden" in mixin.openai_vector_stores
        metadata_store.update.assert_not_called()
        metadata_store.delete.assert_not_called()

    async def test_delete_vector_store_file_uses_delete_authorization_only(self):
        store_info = _make_full_store_info("vs_allowed", "allowed")
        store_info["file_ids"] = ["file_1"]
        store_info["file_counts"] = {
            "total": 1,
            "completed": 1,
            "cancelled": 0,
            "failed": 0,
            "in_progress": 0,
        }
        file_info = {
            "id": "file_1",
            "object": "vector_store.file",
            "usage_bytes": 100,
            "created_at": 1,
            "vector_store_id": "vs_allowed",
            "status": "completed",
            "chunking_strategy": {"type": "auto"},
        }
        actions = []

        async def _fetch_one(table, where, action=Action.READ):
            actions.append(action)
            if action == Action.DELETE:
                return {"store_data": store_info}
            return None

        rows = {TABLE_VECTOR_STORE_FILES: [{"file_data": file_info}]}

        async def _raw_fetch_all(table, **kwargs):
            return MagicMock(data=rows.get(table, []))

        async def _delete(table, where):
            rows.pop(table, None)

        metadata_store = MagicMock()
        metadata_store.fetch_one = AsyncMock(side_effect=_fetch_one)
        metadata_store.sql_store = MagicMock()
        metadata_store.sql_store.fetch_all = AsyncMock(side_effect=_raw_fetch_all)
        metadata_store.sql_store.update_json_fields = AsyncMock(return_value=True)
        metadata_store.delete = AsyncMock(side_effect=_delete)

        mixin = MockVectorStoreMixin(
            inference_api=AsyncMock(),
            files_api=AsyncMock(),
            metadata_store=metadata_store,
        )

        result = await mixin.openai_delete_vector_store_file("vs_allowed", "file_1")

        assert result.deleted is True
        assert actions == [Action.DELETE]
        assert mixin.openai_vector_stores["vs_allowed"]["file_ids"] == []
        metadata_store.delete.assert_awaited()
        metadata_store.sql_store.update_json_fields.assert_awaited()

    async def test_initialize_succeeds_when_policy_and_metadata_store_set(self):
        metadata_store = MagicMock()
        metadata_store.create_table = AsyncMock()
        metadata_store.create_index = AsyncMock()
        metadata_store.add_column_if_not_exists = AsyncMock()
        metadata_store.sql_store = AsyncMock()
        metadata_store.sql_store.fetch_all = AsyncMock(return_value=MagicMock(data=[]))
        metadata_store.sql_store.fetch_one = AsyncMock(return_value=None)
        metadata_store.fetch_all = AsyncMock(return_value=MagicMock(data=[]))

        kvstore = AsyncMock()
        kvstore.get = AsyncMock(return_value="1")
        kvstore.values_in_range = AsyncMock(return_value=[])

        mixin = MockVectorStoreMixin(
            inference_api=AsyncMock(),
            files_api=AsyncMock(),
            kvstore=kvstore,
            metadata_store=metadata_store,
        )
        mixin._policy = [MagicMock()]

        await mixin.initialize_openai_vector_stores()
        await mixin.shutdown()


class TestFileBatchCleanup:
    """Tests for metadata-store file batch cleanup behavior."""

    async def test_cleanup_uses_unfiltered_sql_store_access(self):
        sql_store = AsyncMock()
        sql_store.fetch_all = AsyncMock(
            return_value=MagicMock(
                data=[
                    {
                        "id": "batch_1",
                        "batch_data": {"id": "batch_1", "expires_at": 1},
                    }
                ]
            )
        )
        sql_store.delete = AsyncMock()

        metadata_store = MagicMock()
        metadata_store.sql_store = sql_store
        metadata_store.fetch_all = AsyncMock(side_effect=AssertionError("filtered fetch_all should not be used"))

        mixin = MockVectorStoreMixin(
            inference_api=AsyncMock(),
            files_api=AsyncMock(),
            kvstore=AsyncMock(),
            metadata_store=metadata_store,
        )
        mixin.openai_file_batches = {"batch_1": {"id": "batch_1"}}

        await mixin._cleanup_expired_file_batches()

        metadata_store.fetch_all.assert_not_called()
        sql_store.fetch_all.assert_called_once_with(table="vector_store_file_batches")
        sql_store.delete.assert_called_once_with(
            table="vector_store_file_batches",
            where={"id": "batch_1"},
        )
        assert "batch_1" not in mixin.openai_file_batches


class TestBeforeCursorPagination:
    """A `before` cursor must return the page immediately preceding it, not the head of the list."""

    async def test_list_vector_stores_before_returns_previous_page(self):
        mixin = MockVectorStoreMixin(inference_api=AsyncMock(), files_api=AsyncMock())
        for i in range(1, 7):
            store_info = _make_full_store_info(f"vs_{i}", f"store {i}")
            store_info["created_at"] = i
            mixin.openai_vector_stores[f"vs_{i}"] = store_info

        third_page = await mixin.openai_list_vector_stores(limit=2, order="asc", after="vs_4")
        assert [store.id for store in third_page.data] == ["vs_5", "vs_6"]

        previous_page = await mixin.openai_list_vector_stores(limit=2, order="asc", before=third_page.first_id)
        assert [store.id for store in previous_page.data] == ["vs_3", "vs_4"]
        assert previous_page.first_id == "vs_3"
        assert previous_page.last_id == "vs_4"
        assert previous_page.has_more is True

        first_page = await mixin.openai_list_vector_stores(limit=2, order="asc", before=previous_page.first_id)
        assert [store.id for store in first_page.data] == ["vs_1", "vs_2"]
        assert first_page.has_more is False

    async def test_list_files_in_vector_store_before_returns_previous_page(self):
        mixin = MockVectorStoreMixin(inference_api=AsyncMock(), files_api=AsyncMock())
        file_ids = [f"file_{i}" for i in range(1, 7)]
        files = {
            file_id: {
                "id": file_id,
                "usage_bytes": 0,
                "created_at": i,
                "vector_store_id": "vs_1",
                "status": "completed",
                "chunking_strategy": VectorStoreChunkingStrategyAuto().model_dump(),
            }
            for i, file_id in enumerate(file_ids, start=1)
        }
        mixin.openai_vector_stores["vs_1"] = {"id": "vs_1", "file_ids": file_ids}
        mixin._load_openai_vector_store_files = AsyncMock(return_value=list(files.values()))

        previous_page = await mixin.openai_list_files_in_vector_store(
            vector_store_id="vs_1", limit=2, order="desc", before="file_2"
        )
        assert [file.id for file in previous_page.data] == ["file_4", "file_3"]
        assert previous_page.has_more is True


class TestStoresAcrossServers:
    """Two mixins share one metadata store but keep their own in-memory state, as server replicas do."""

    @pytest.fixture
    async def metadata_store(self, tmp_path):
        sql_store = SqlAlchemySqlStoreImpl(SqliteSqlStoreConfig(db_path=str(tmp_path / "vector_stores.db")))
        store = AuthorizedSqlStore(sql_store, default_policy(), TenancyMode.DISABLED, None)
        yield store
        await sql_store.shutdown()

    @pytest.fixture
    async def workers(self, metadata_store):
        a, b = self._worker(metadata_store), self._worker(metadata_store)
        await a._create_metadata_tables()
        return a, b

    @staticmethod
    def _worker(metadata_store: AuthorizedSqlStore) -> MockVectorStoreMixin:
        files_api = AsyncMock()
        files_api.openai_retrieve_file = AsyncMock(side_effect=lambda req: MagicMock(filename=f"{req.file_id}.txt"))

        async def _process_file(req):
            chunk_id = f"{req.file_id}-chunk-0"
            return MagicMock(
                chunks=[
                    Chunk(
                        content=f"text of {req.file_id}",
                        chunk_id=chunk_id,
                        metadata={"document_id": req.file_id},
                        chunk_metadata=ChunkMetadata(document_id=req.file_id, chunk_id=chunk_id),
                    )
                ]
            )

        file_processor_api = AsyncMock()
        file_processor_api.process_file = AsyncMock(side_effect=_process_file)

        inference_api = AsyncMock()
        inference_api.openai_embeddings = AsyncMock(
            side_effect=lambda params: MagicMock(data=[MagicMock(embedding=[0.1, 0.2]) for _ in params.input])
        )
        return MockVectorStoreMixin(
            inference_api=inference_api,
            files_api=files_api,
            file_processor_api=file_processor_api,
            metadata_store=metadata_store,
        )

    @staticmethod
    async def _create_store(worker: MockVectorStoreMixin) -> str:
        store = await worker.openai_create_vector_store(
            OpenAICreateVectorStoreRequestWithExtraBody(
                name="store", embedding_model="test-model", embedding_dimension=2, provider_id="test"
            )
        )
        return store.id

    @staticmethod
    def _worker(metadata_store: AuthorizedSqlStore) -> MockVectorStoreMixin:
        files_api = AsyncMock()
        files_api.openai_retrieve_file = AsyncMock(side_effect=lambda req: MagicMock(filename=f"{req.file_id}.txt"))

        async def _process_file(req):
            chunk_id = f"{req.file_id}-chunk-0"
            return MagicMock(
                chunks=[
                    Chunk(
                        content=f"text of {req.file_id}",
                        chunk_id=chunk_id,
                        metadata={"document_id": req.file_id},
                        chunk_metadata=ChunkMetadata(document_id=req.file_id, chunk_id=chunk_id),
                    )
                ]
            )

        file_processor_api = AsyncMock()
        file_processor_api.process_file = AsyncMock(side_effect=_process_file)

        inference_api = AsyncMock()
        inference_api.openai_embeddings = AsyncMock(
            side_effect=lambda params: MagicMock(data=[MagicMock(embedding=[0.1, 0.2]) for _ in params.input])
        )
        return MockVectorStoreMixin(
            inference_api=inference_api,
            files_api=files_api,
            file_processor_api=file_processor_api,
            metadata_store=metadata_store,
        )

    @staticmethod
    async def _create_store(worker: MockVectorStoreMixin) -> str:
        store = await worker.openai_create_vector_store(
            OpenAICreateVectorStoreRequestWithExtraBody(
                name="store", embedding_model="test-model", embedding_dimension=2, provider_id="test"
            )
        )
        return store.id

    @staticmethod
    def _hold_processing(worker: MockVectorStoreMixin, started: asyncio.Event, release: asyncio.Event) -> None:
        process_file = worker.file_processor_api.process_file.side_effect

        async def _held(req):
            started.set()
            await release.wait()
            return await process_file(req)

        worker.file_processor_api.process_file.side_effect = _held

    @staticmethod
    async def _rows(metadata_store: AuthorizedSqlStore, table: str, store_id: str) -> list:
        result = await metadata_store.sql_store.fetch_all(table=table, where={"store_id": store_id})
        return result.data

    @staticmethod
    def _hold_processing(worker: MockVectorStoreMixin, started: asyncio.Event, release: asyncio.Event) -> None:
        process_file = worker.file_processor_api.process_file.side_effect

        async def _held(req):
            started.set()
            await release.wait()
            return await process_file(req)

        worker.file_processor_api.process_file.side_effect = _held

    @staticmethod
    async def _rows(metadata_store: AuthorizedSqlStore, table: str, store_id: str) -> list:
        result = await metadata_store.sql_store.fetch_all(table=table, where={"store_id": store_id})
        return result.data

    @staticmethod
    async def _set_last_active(metadata_store: AuthorizedSqlStore, store_id: str, at: int | None) -> None:
        """Make a store look last used at `at`, in both places its use is kept."""
        row = await metadata_store.sql_store.fetch_one(table=TABLE_VECTOR_STORES, where={"id": store_id})
        await metadata_store.sql_store.update(
            table=TABLE_VECTOR_STORES,
            data={"store_data": {**row["store_data"], "last_active_at": at}, "last_active_at": at},
            where={"id": store_id},
        )

    @staticmethod
    async def _search(worker: MockVectorStoreMixin, store_id: str) -> None:
        worker.query_chunks = AsyncMock(return_value=MagicMock(chunks=[], scores=[]))
        await worker.openai_search_vector_store(store_id, OpenAISearchVectorStoreRequest(query="q"))

    @pytest.mark.parametrize("use", ["search", "attach", "update"])
    async def test_using_a_store_moves_last_active_at(self, workers, metadata_store, use):
        a, b = workers
        store_id = await self._create_store(a)
        long_ago = int(time.time()) - 30 * 86400
        await self._set_last_active(metadata_store, store_id, long_ago)

        # Looking at a store is not using it.
        await a.openai_list_vector_stores()
        await a.openai_list_files_in_vector_store(store_id)
        assert (await a.openai_retrieve_vector_store(store_id)).last_active_at == long_ago

        before = int(time.time())
        if use == "search":
            await self._search(a, store_id)
        elif use == "attach":
            await a.openai_attach_file_to_vector_store(store_id, OpenAIAttachFileRequest(file_id="file-1"))
        else:
            await a.openai_update_vector_store(store_id, OpenAIUpdateVectorStoreRequest(name="renamed"))

        assert (await b.openai_retrieve_vector_store(store_id)).last_active_at >= before
        row = await metadata_store.sql_store.fetch_one(table=TABLE_VECTOR_STORES, where={"id": store_id})
        assert row["last_active_at"] >= before

    async def test_searches_of_a_busy_store_do_not_each_write(self, workers, metadata_store):
        a, _ = workers
        store_id = await self._create_store(a)
        recent = int(time.time()) - LAST_ACTIVE_RESOLUTION_SECONDS + 60
        await self._set_last_active(metadata_store, store_id, recent)

        await self._search(a, store_id)

        assert (await a.openai_retrieve_vector_store(store_id)).last_active_at == recent

    async def test_recording_a_search_does_not_undo_an_update_on_another_worker(self, workers, metadata_store):
        a, b = workers
        store_id = await self._create_store(a)
        await self._set_last_active(metadata_store, store_id, 1)
        read_store = a._get_authorized_openai_vector_store

        async def _read_then_other_worker_updates(vector_store_id, action=Action.READ):
            store_info = await read_store(vector_store_id, action)
            await b.openai_update_vector_store(
                store_id,
                OpenAIUpdateVectorStoreRequest(
                    name="renamed", expires_after=VectorStoreExpirationAfter(anchor="last_active_at", days=30)
                ),
            )
            return store_info

        a._get_authorized_openai_vector_store = _read_then_other_worker_updates
        await self._search(a, store_id)

        store = await b.openai_retrieve_vector_store(store_id)
        assert store.name == "renamed"
        assert store.expires_after.days == 30

    async def test_search_answers_when_its_use_cannot_be_recorded(self, workers, metadata_store):
        a, _ = workers
        store_id = await self._create_store(a)
        await self._set_last_active(metadata_store, store_id, 1)
        metadata_store.sql_store.update = AsyncMock(side_effect=RuntimeError("quotes the row"))

        with patch("ogx.providers.utils.memory.openai_vector_store_mixin.logger") as logger:
            await self._search(a, store_id)

        a.query_chunks.assert_awaited_once()
        # A database error can quote values, so the line has its type only.
        assert logger.warning.call_args.kwargs == {"vector_store_id": store_id, "error_type": "RuntimeError"}

    @staticmethod
    async def _recording(metadata_store: AuthorizedSqlStore) -> tuple[int, int]:
        row = await metadata_store.sql_store.fetch_one(table=TABLE_VECTOR_STORE_USE, where={"id": "current"})
        return row["recorded_since"], row["recorded_until"]

    @pytest.mark.parametrize(
        "silence,starts_again", [(USE_RECORDING_GAP_SECONDS - 10, False), (USE_RECORDING_GAP_SECONDS + 10, True)]
    )
    async def test_recording_of_uses_starts_again_after_a_silence(self, workers, metadata_store, silence, starts_again):
        """In a silence every server running may have been one that records no uses."""
        a, _ = workers
        now = int(time.time())
        await metadata_store.sql_store.insert(
            TABLE_VECTOR_STORE_USE,
            {"id": "current", "recorded_since": now - 5000, "recorded_until": now - silence},
        )

        await a._record_that_uses_are_recorded()

        since, until = await self._recording(metadata_store)
        assert until >= now
        assert (since >= now) == starts_again
        assert starts_again or since == now - 5000

    async def test_a_server_says_that_it_records_uses_until_it_stops(self, metadata_store):
        a = self._worker(metadata_store)
        with patch("ogx.providers.utils.memory.openai_vector_store_mixin.USE_RECORDING_INTERVAL_SECONDS", 0.01):
            before = int(time.time())
            await a.initialize_openai_vector_stores()
            since, _ = await self._recording(metadata_store)
            assert since >= before

            await metadata_store.sql_store.update(
                table=TABLE_VECTOR_STORE_USE, data={"recorded_until": since - 60}, where={"id": "current"}
            )
            await asyncio.sleep(0.2)
            assert (await self._recording(metadata_store))[1] >= before

            await a.shutdown()
            await metadata_store.sql_store.update(
                table=TABLE_VECTOR_STORE_USE, data={"recorded_until": since - 60}, where={"id": "current"}
            )
            await asyncio.sleep(0.1)
            assert (await self._recording(metadata_store))[1] == since - 60

    async def test_store_record_carries_what_older_servers_read(self, workers, metadata_store):
        """They know a store's files from file_ids alone, and may run beside this version or after it."""
        a, b = workers

        async def _stored() -> tuple[list[str], int, int]:
            row = await metadata_store.sql_store.fetch_one(table=TABLE_VECTOR_STORES, where={"id": store_id})
            info = row["store_data"]
            return sorted(info["file_ids"]), info["file_counts"]["total"], info["usage_bytes"]

        store_id = await self._create_store(a)
        assert await _stored() == ([], 0, 0)
        await a.openai_attach_file_to_vector_store(store_id, OpenAIAttachFileRequest(file_id="file-1"))
        await b.openai_attach_file_to_vector_store(store_id, OpenAIAttachFileRequest(file_id="file-2"))
        assert await _stored() == (["file-1", "file-2"], 2, 2 * len("text of file-1"))
        await a.openai_delete_vector_store_file(store_id, "file-1")
        assert await _stored() == (["file-2"], 1, len("text of file-2"))

    async def test_attach_to_a_store_an_older_server_deleted_leaves_nothing(self, workers, metadata_store):
        """An older server deletes the store's own record and nothing else."""
        a, _ = workers
        store_id = await self._create_store(a)
        a.unregister_vector_store = AsyncMock()
        started, release = asyncio.Event(), asyncio.Event()
        self._hold_processing(a, started, release)
        attach = asyncio.create_task(
            a.openai_attach_file_to_vector_store(store_id, OpenAIAttachFileRequest(file_id="file-1"))
        )
        await started.wait()
        await metadata_store.sql_store.delete(table=TABLE_VECTOR_STORES, where={"id": store_id})
        release.set()

        assert (await attach).status == "cancelled"
        a.unregister_vector_store.assert_awaited_once_with(store_id)
        assert await self._rows(metadata_store, TABLE_VECTOR_STORE_FILES, store_id) == []
        assert await self._rows(metadata_store, TABLE_VECTOR_STORE_FILE_CONTENTS, store_id) == []

    async def test_failed_drop_of_the_vector_db_keeps_the_store_to_delete_again(self, workers, metadata_store):
        a, b = workers
        store_id = await self._create_store(a)
        kept_id = await self._create_store(a)
        for sid in (store_id, kept_id):
            await a.openai_attach_file_to_vector_store(sid, OpenAIAttachFileRequest(file_id="file-1"))
        b.unregister_vector_store = AsyncMock(side_effect=RuntimeError("drop failed"))

        with pytest.raises(RuntimeError, match="drop failed"):
            await b.openai_delete_vector_store(store_id)
        assert (await a.openai_retrieve_vector_store(store_id)).id == store_id

        b.unregister_vector_store = AsyncMock()
        assert (await b.openai_delete_vector_store(store_id)).deleted
        b.unregister_vector_store.assert_awaited_with(store_id)
        with pytest.raises(VectorStoreNotFoundError):
            await a.openai_retrieve_vector_store(store_id)

        # The other store, which holds the same file, keeps its rows.
        assert await self._rows(metadata_store, TABLE_VECTOR_STORE_FILES, store_id) == []
        assert await self._rows(metadata_store, TABLE_VECTOR_STORE_FILE_CONTENTS, store_id) == []
        assert len(await self._rows(metadata_store, TABLE_VECTOR_STORE_FILES, kept_id)) == 1
        assert len(await self._rows(metadata_store, TABLE_VECTOR_STORE_FILE_CONTENTS, kept_id)) == 1

    @staticmethod
    async def _listed(worker: MockVectorStoreMixin, store_id: str) -> list[str]:
        return sorted(file.id for file in (await worker.openai_list_files_in_vector_store(store_id)).data)

    @staticmethod
    async def _stored(metadata_store: AuthorizedSqlStore, store_id: str) -> dict:
        row = await metadata_store.sql_store.fetch_one(table=TABLE_VECTOR_STORES, where={"id": store_id})
        return row["store_data"]

    @staticmethod
    async def _attach(worker: MockVectorStoreMixin, store_id: str, file_id: str) -> VectorStoreFileObject:
        return await worker.openai_attach_file_to_vector_store(store_id, OpenAIAttachFileRequest(file_id=file_id))

    async def test_writes_at_the_same_moment_on_two_servers_all_take_effect(self, workers, metadata_store):
        a, b = workers
        store_id = await self._create_store(a)
        for file_id in ("file-1", "file-2", "file-3"):
            await self._attach(a, store_id, file_id)

        # Both have changed their rows before either writes the store's list.
        all_changed = asyncio.Barrier(3)
        for worker in (a, b):
            save = worker._save_file_list

            async def _wait_for_the_others(sid, save=save):
                await all_changed.wait()
                return await save(sid)

            worker._save_file_list = _wait_for_the_others
        async with asyncio.timeout(5):
            await asyncio.gather(
                a.openai_delete_vector_store_file(store_id, "file-1"),
                b.openai_delete_vector_store_file(store_id, "file-2"),
                self._attach(b, store_id, "file-4"),
            )

        for worker in workers:
            assert await self._listed(worker, store_id) == ["file-3", "file-4"]
        stored = await self._stored(metadata_store, store_id)
        assert sorted(stored["file_ids"]) == ["file-3", "file-4"]
        assert stored["file_counts"]["total"] == 2
        assert stored["usage_bytes"] == 2 * len("text of file-3")

    async def test_list_is_written_again_when_rows_changed_meanwhile(self, workers, metadata_store):
        """The slower of two servers must not leave the list as it was before the other's change."""
        a, b = workers
        store_id = await self._create_store(a)
        for file_id in ("file-1", "file-2"):
            await self._attach(a, store_id, file_id)
        load, changed = a._load_openai_vector_store_files, False

        async def _load_then_other_server_detaches(sid):
            nonlocal changed
            files = await load(sid)
            if not changed:
                changed = True
                await b.openai_delete_vector_store_file(sid, "file-1")
            return files

        a._load_openai_vector_store_files = _load_then_other_server_detaches
        await a._save_file_list(store_id)

        assert (await self._stored(metadata_store, store_id))["file_ids"] == ["file-2"]

    @pytest.mark.parametrize("again_on", [0, 1])
    async def test_attach_sent_again_while_the_first_runs_lists_the_file_once(self, workers, metadata_store, again_on):
        a = workers[0]
        again = workers[again_on]
        store_id = await self._create_store(a)
        first_started, first_release = asyncio.Event(), asyncio.Event()
        self._hold_processing(a, first_started, first_release)
        first = asyncio.create_task(self._attach(a, store_id, "file-1"))
        await first_started.wait()
        second_started, second_release = asyncio.Event(), asyncio.Event()
        self._hold_processing(again, second_started, second_release)
        second = asyncio.create_task(self._attach(again, store_id, "file-1"))
        await second_started.wait()
        second_release.set()
        first_release.set()
        await first
        await second

        assert await self._listed(a, store_id) == ["file-1"]
        assert (await self._stored(metadata_store, store_id))["file_ids"] == ["file-1"]

        await a.openai_delete_vector_store_file(store_id, "file-1")
        for worker in workers:
            assert await self._listed(worker, store_id) == []
        assert (await self._stored(metadata_store, store_id))["file_ids"] == []
        assert await self._rows(metadata_store, TABLE_VECTOR_STORE_FILE_CONTENTS, store_id) == []

    async def test_delete_that_failed_halfway_can_be_finished_file_by_file(self, workers, metadata_store):
        """Some callers list and detach a store's files before they delete it."""
        a, b = workers
        store_id = await self._create_store(a)
        await self._attach(a, store_id, "file-1")
        b.unregister_vector_store = AsyncMock(side_effect=RuntimeError("drop failed"))
        with pytest.raises(RuntimeError, match="drop failed"):
            await b.openai_delete_vector_store(store_id)

        rows = await self._rows(metadata_store, TABLE_VECTOR_STORE_FILES, store_id)
        assert len((await self._stored(metadata_store, store_id))["file_ids"]) == len(rows)
        for file_id in await self._listed(a, store_id):
            await a.openai_delete_vector_store_file(store_id, file_id)
        assert (await a.openai_delete_vector_store(store_id)).deleted
        with pytest.raises(VectorStoreNotFoundError):
            await b.openai_retrieve_vector_store(store_id)

    async def test_attach_that_ends_while_its_store_is_deleted_leaves_nothing(self, workers, metadata_store):
        """The file's rows land after the store's rows went and before the store itself does."""
        a, b = workers
        store_id = await self._create_store(a)
        delete_store = b._delete_openai_vector_store_from_storage

        async def _attach_ends_first(sid):
            await self._attach(a, sid, "file-1")
            await delete_store(sid)

        b._delete_openai_vector_store_from_storage = _attach_ends_first
        await b.openai_delete_vector_store(store_id)

        assert await self._rows(metadata_store, TABLE_VECTOR_STORE_FILES, store_id) == []
        assert await self._rows(metadata_store, TABLE_VECTOR_STORE_FILE_CONTENTS, store_id) == []

    async def test_deleted_store_does_not_come_back_with_an_attach(self, workers, metadata_store):
        a, b = workers
        store_id = await self._create_store(a)
        save_file = a._save_openai_vector_store_file

        async def _store_goes_after_the_row_is_saved(*args):
            await save_file(*args)
            await b.openai_delete_vector_store(store_id)

        a._save_openai_vector_store_file = _store_goes_after_the_row_is_saved
        assert (await self._attach(a, store_id, "file-1")).status == "cancelled"

        for table, column in ((TABLE_VECTOR_STORES, "id"), (TABLE_VECTOR_STORE_FILES, "store_id")):
            left = await metadata_store.sql_store.fetch_all(table=table, where={column: store_id})
            assert left.data == []

    async def test_store_with_a_damaged_list_works_again(self, workers, metadata_store):
        """Older servers could leave a list that names a file with no row, one twice, or lacks one."""
        a, b = workers
        store_id = await self._create_store(a)
        for file_id in ("file-1", "file-2"):
            await self._attach(a, store_id, file_id)
        stored = await self._stored(metadata_store, store_id)
        await metadata_store.sql_store.update(
            table=TABLE_VECTOR_STORES,
            data={"store_data": {**stored, "file_ids": ["file-gone", "file-1", "file-1"]}},
            where={"id": store_id},
        )

        for worker in workers:
            assert await self._listed(worker, store_id) == ["file-1", "file-2"]
        assert (await b.openai_retrieve_vector_store_file(store_id, "file-2")).id == "file-2"
        with pytest.raises(ValueError, match="not found"):
            await b.openai_retrieve_vector_store_file(store_id, "file-gone")
        assert (await self._attach(b, store_id, "file-gone")).status == "completed"
        await a.openai_delete_vector_store_file(store_id, "file-1")

        assert await self._listed(b, store_id) == ["file-2", "file-gone"]
        assert sorted((await self._stored(metadata_store, store_id))["file_ids"]) == ["file-2", "file-gone"]

    async def test_detach_corrects_stale_totals(self, workers, metadata_store):
        """Detaching gives back the file's share of usage_bytes, whatever the total was (#6542, #6550)."""
        a, _ = workers
        store_id = await self._create_store(a)
        for file_id in ("file-1", "file-2"):
            await self._attach(a, store_id, file_id)
        stored = await self._stored(metadata_store, store_id)
        await metadata_store.sql_store.update(
            table=TABLE_VECTOR_STORES, data={"store_data": {**stored, "usage_bytes": 1}}, where={"id": store_id}
        )

        await a.openai_delete_vector_store_file(store_id, "file-1")

        store = await a.openai_retrieve_vector_store(store_id)
        assert (store.usage_bytes, store.file_counts.total) == (len("text of file-2"), 1)

    async def test_deleting_a_store_does_not_load_its_text(self, workers, metadata_store):
        a, _ = workers
        store_id = await self._create_store(a)
        await self._attach(a, store_id, "file-1")
        fetch_all, tables = metadata_store.sql_store.fetch_all, []

        async def _record(table, **kwargs):
            tables.append(table)
            return await fetch_all(table=table, **kwargs)

        metadata_store.sql_store.fetch_all = _record
        await a.openai_delete_vector_store(store_id)

        assert TABLE_VECTOR_STORE_FILE_CONTENTS not in tables

    async def test_deleting_a_store_on_kvstore_removes_its_files(self, tmp_path):
        kvstore = SqliteKVStoreImpl(SqliteKVStoreConfig(db_path=str(tmp_path / "kv.db")))
        await kvstore.initialize()
        a = self._worker(None)
        a.kvstore = kvstore
        gone, kept = await self._create_store(a), await self._create_store(a)
        for store_id in (gone, kept):
            for file_id in ("file-1", "file-2"):
                await self._attach(a, store_id, file_id)
        await a.openai_delete_vector_store_file(kept, "file-1")
        assert await self._listed(a, kept) == ["file-2"]

        await a.openai_delete_vector_store(gone)

        assert await a._load_openai_vector_store_files(gone) == []
        assert await a._load_openai_vector_store_file_contents(gone, "file-1") == []
        assert await a._load_openai_vector_store_file_contents(kept, "file-2") != []

    @pytest.mark.parametrize("change", ["attach", "detach"])
    async def test_writing_the_file_list_keeps_what_the_owner_changed_meanwhile(self, workers, metadata_store, change):
        """The owner's change lands right before the list is written, after everything that write reads."""
        a, b = workers
        store_id = await self._create_store(a)
        await self._attach(a, store_id, "file-1")
        write = metadata_store.sql_store.update_json_fields
        changed = False

        async def _owner_changes_first(**kwargs):
            nonlocal changed
            if not changed:
                changed = True
                await b.openai_update_vector_store(
                    store_id,
                    OpenAIUpdateVectorStoreRequest(
                        name="renamed",
                        expires_after=VectorStoreExpirationAfter(anchor="last_active_at", days=30),
                        metadata={"kept": "yes"},
                    ),
                )
            return await write(**kwargs)

        metadata_store.sql_store.update_json_fields = _owner_changes_first
        if change == "attach":
            await self._attach(a, store_id, "file-2")
        else:
            await a.openai_delete_vector_store_file(store_id, "file-1")

        for worker in workers:
            store = await worker.openai_retrieve_vector_store(store_id)
            assert (store.name, store.expires_after.days, store.metadata) == ("renamed", 30, {"kept": "yes"})
            assert store.file_counts.total == (2 if change == "attach" else 0)

    async def test_owners_change_keeps_the_file_list_written_meanwhile(self, workers, metadata_store):
        a, b = workers
        store_id = await self._create_store(a)
        read = b._get_authorized_openai_vector_store

        async def _read_then_other_server_attaches(vector_store_id, action=Action.READ):
            store_info = await read(vector_store_id, action)
            await self._attach(a, vector_store_id, "file-1")
            return store_info

        b._get_authorized_openai_vector_store = _read_then_other_server_attaches
        await b.openai_update_vector_store(store_id, OpenAIUpdateVectorStoreRequest(name="renamed"))

        stored = await self._stored(metadata_store, store_id)
        assert (stored["name"], stored["file_ids"], stored["file_counts"]["total"]) == ("renamed", ["file-1"], 1)

    async def test_changing_a_store_deleted_meanwhile_is_not_found(self, workers, metadata_store):
        a, b = workers
        store_id = await self._create_store(a)
        read = b._get_authorized_openai_vector_store

        async def _read_then_other_server_deletes(vector_store_id, action=Action.READ):
            store_info = await read(vector_store_id, action)
            await a.openai_delete_vector_store(vector_store_id)
            return store_info

        b._get_authorized_openai_vector_store = _read_then_other_server_deletes
        with pytest.raises(VectorStoreNotFoundError):
            await b.openai_update_vector_store(store_id, OpenAIUpdateVectorStoreRequest(name="renamed"))

    async def test_file_rows_are_indexed_by_store(self, workers, metadata_store):
        def _indexes(connection):
            return {
                table: [index["column_names"] for index in inspect(connection).get_indexes(table)]
                for table in (TABLE_VECTOR_STORE_FILES, TABLE_VECTOR_STORE_FILE_CONTENTS)
            }

        async with metadata_store.sql_store._engine.connect() as connection:
            indexes = await connection.run_sync(_indexes)
        assert ["store_id"] in indexes[TABLE_VECTOR_STORE_FILES]
        assert ["store_id", "file_id", "chunk_index"] in indexes[TABLE_VECTOR_STORE_FILE_CONTENTS]

    async def test_start_goes_on_when_another_server_made_the_same_table(self, metadata_store):
        a = self._worker(metadata_store)
        create_index, collided = metadata_store.create_index, False

        async def _collide_once(*args):
            nonlocal collided
            if not collided:
                collided = True
                raise RuntimeError("already exists")
            await create_index(*args)

        metadata_store.create_index = _collide_once
        with patch("ogx.providers.utils.memory.openai_vector_store_mixin.random.random", return_value=0):
            await a.initialize_openai_vector_stores()
            await a.shutdown()

            metadata_store.create_index = AsyncMock(side_effect=RuntimeError("no such database"))
            with pytest.raises(RuntimeError, match="no such database"):
                await self._worker(metadata_store).initialize_openai_vector_stores()

    @pytest.mark.parametrize("odd", ["\ud83d", "\ude00", "\u0000"])
    async def test_store_with_odd_text_works_until_it_is_deleted(self, workers, metadata_store, odd):
        """A client that cuts a text in the middle of an emoji leaves half of it, which no response can carry."""
        a, b = workers
        store_id = await self._create_store(a)
        metadata = {"note": f"cut {odd}", odd: [{"nested": odd}], "plain": "\\ud83d"}
        await self._attach(a, store_id, "file-1")
        await b.openai_update_vector_store(store_id, OpenAIUpdateVectorStoreRequest(metadata=metadata))
        await self._attach(a, store_id, "file-2")
        await b.openai_delete_vector_store_file(store_id, "file-1")

        # What the owner wrote is kept as it is, and what is sent back can be sent.
        assert (await self._stored(metadata_store, store_id))["metadata"] == metadata
        for store in (
            await a.openai_retrieve_vector_store(store_id),
            (await b.openai_list_vector_stores()).data[0],
            await b.openai_update_vector_store(store_id, OpenAIUpdateVectorStoreRequest(name="renamed")),
        ):
            assert store.model_dump_json().encode("utf-8")
            assert store.metadata["plain"] == "\\ud83d"
        assert await self._listed(a, store_id) == ["file-2"]

        assert (await a.openai_delete_vector_store(store_id)).deleted
        with pytest.raises(VectorStoreNotFoundError):
            await b.openai_retrieve_vector_store(store_id)

    async def test_deleting_a_store_does_not_depend_on_writing_its_list(self, workers):
        a, _ = workers
        store_id = await self._create_store(a)
        await self._attach(a, store_id, "file-1")
        a._save_file_list = AsyncMock(side_effect=RuntimeError("the list cannot be written"))

        assert (await a.openai_delete_vector_store(store_id)).deleted
