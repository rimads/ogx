# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import inspect

from ogx.core.access_control.access_control import default_policy
from ogx.core.access_control.datatypes import Action
from ogx.core.datatypes import TenancyMode
from ogx.core.storage.datatypes import SqliteKVStoreConfig
from ogx.core.storage.kvstore.sqlite.sqlite import SqliteKVStoreImpl
from ogx.core.storage.sqlstore.authorized_sqlstore import AuthorizedSqlStore
from ogx.core.storage.sqlstore.sqlalchemy_sqlstore import SqlAlchemySqlStoreImpl
from ogx.core.storage.sqlstore.sqlstore import SqliteSqlStoreConfig
from ogx.providers.utils.memory.openai_vector_store_mixin import (
    LAST_ACTIVE_RESOLUTION_SECONDS,
    TABLE_VECTOR_STORE_FILE_CONTENTS,
    TABLE_VECTOR_STORE_FILES,
    TABLE_VECTOR_STORE_USE,
    TABLE_VECTOR_STORES,
    USE_RECORDING_GAP_SECONDS,
)
from ogx_api import (
    OpenAICreateVectorStoreRequestWithExtraBody,
    OpenAISearchVectorStoreRequest,
    OpenAIUpdateVectorStoreRequest,
    VectorStoreFileObject,
    VectorStoreNotFoundError,
)
from ogx_api.vector_io.models import Chunk, ChunkMetadata, OpenAIAttachFileRequest, VectorStoreExpirationAfter
from tests.unit.providers.utils.memory.test_openai_vector_store_mixin import MockVectorStoreMixin

# What a store made by _create_store says about its registration, next to its owner's metadata.
REGISTERED_METADATA = {"provider_id": "test", "embedding_model": "test-model", "embedding_dimension": "2"}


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
            assert (store.name, store.expires_after.days) == ("renamed", 30)
            assert store.metadata == {"kept": "yes", **REGISTERED_METADATA}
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

    async def test_metadata_is_replaced_but_not_how_the_store_was_registered(self, workers):
        """These workers have no lookup of a registration, so it is known from the record alone."""
        a, b = workers
        store_id = await self._create_store(a)

        for metadata in ({"team": "a", "left_out_next": "1"}, {"team": "b"}, {}):
            await a.openai_update_vector_store(store_id, OpenAIUpdateVectorStoreRequest(metadata=metadata))
            assert (await b.openai_retrieve_vector_store(store_id)).metadata == {**metadata, **REGISTERED_METADATA}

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
        assert (await self._stored(metadata_store, store_id))["metadata"] == {**metadata, **REGISTERED_METADATA}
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
