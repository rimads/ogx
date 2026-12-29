# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""A store's owner may change its metadata. How the store was registered, kept next to it, is not theirs to change."""

import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from ogx_api import OpenAICreateVectorStoreRequestWithExtraBody, OpenAIUpdateVectorStoreRequest, VectorStore
from ogx_api.vector_io.models import Chunk, ChunkMetadata, OpenAIAttachFileRequest

DIMENSION = 768

CHANGES = {
    "replaced": {"team": "a"},
    "emptied": {},
    "other model": {"team": "a", "embedding_model": "other"},
    "other model and dimension": {"embedding_model": "other", "embedding_dimension": "7"},
    "blank model and dimension": {"embedding_model": "", "embedding_dimension": ""},
}


@pytest.fixture(params=CHANGES.values(), ids=CHANGES.keys())
def change(request):
    return request.param


@pytest.fixture
async def store(vector_io_adapter):
    """Return the id of a store made as the router makes one, and the metadata that says how."""
    store_id = f"vs_{uuid.uuid4()}"
    registered = {
        "provider_id": "test_provider",
        "provider_vector_store_id": store_id,
        "embedding_model": "test_model",
        "embedding_dimension": str(DIMENSION),
    }
    await vector_io_adapter.register_vector_store(
        VectorStore(
            identifier=store_id,
            provider_id="test_provider",
            provider_resource_id=store_id,
            embedding_model="test_model",
            embedding_dimension=DIMENSION,
        )
    )
    created = await vector_io_adapter.openai_create_vector_store(
        OpenAICreateVectorStoreRequestWithExtraBody.model_validate(
            {"name": "store", "metadata": {"first": "1"}, **registered, "embedding_dimension": DIMENSION}
        )
    )
    assert created.metadata == {"first": "1", **registered}
    return store_id, registered


async def _change(adapter, store_id: str, metadata: dict) -> dict:
    changed = await adapter.openai_update_vector_store(store_id, OpenAIUpdateVectorStoreRequest(metadata=metadata))
    assert changed.metadata == (await adapter.openai_retrieve_vector_store(store_id)).metadata
    return changed.metadata


async def _replace_as_an_older_server(adapter, store_id: str, metadata: dict) -> None:
    await adapter._update_openai_vector_store(store_id, {"metadata": metadata})


async def _attach(adapter, store_id: str) -> tuple[str, str, int]:
    """Attach a new file and return its status and the model and dimension it was embedded with."""
    file_id = f"file-{uuid.uuid4()}"
    chunk = Chunk(
        content="text",
        chunk_id="chunk-0",
        metadata={"document_id": file_id},
        chunk_metadata=ChunkMetadata(document_id=file_id, chunk_id="chunk-0"),
    )
    adapter.files_api = AsyncMock()
    adapter.files_api.openai_retrieve_file.return_value = MagicMock(filename="notes.txt")
    adapter.file_processor_api = AsyncMock()
    adapter.file_processor_api.process_file.return_value = MagicMock(chunks=[chunk])
    adapter.inference_api = AsyncMock()
    adapter.inference_api.openai_embeddings.return_value = MagicMock(data=[MagicMock(embedding=[0.1] * DIMENSION)])
    adapter.insert_chunks = AsyncMock()

    attached = await adapter.openai_attach_file_to_vector_store(store_id, OpenAIAttachFileRequest(file_id=file_id))

    adapter.inference_api.openai_embeddings.assert_awaited_once()
    request = adapter.inference_api.openai_embeddings.await_args.args[0]
    return attached.status, request.model, request.dimensions


async def test_file_attaches_after_the_metadata_was_changed(vector_io_adapter, store, change):
    store_id, registered = store

    assert await _change(vector_io_adapter, store_id, change) == {**change, **registered}

    assert await _attach(vector_io_adapter, store_id) == ("completed", "test_model", DIMENSION)
    # An older server reads the model from the record.
    stored = (await vector_io_adapter._load_openai_vector_stores())[store_id]
    assert stored["metadata"] == {**change, **registered}


async def test_owners_fields_are_replaced_each_time(vector_io_adapter, store):
    store_id, registered = store
    await _change(vector_io_adapter, store_id, {"team": "a", "left_out_next": "1"})

    assert await _change(vector_io_adapter, store_id, {"team": "b"}) == {"team": "b", **registered}

    renamed = await vector_io_adapter.openai_update_vector_store(store_id, OpenAIUpdateVectorStoreRequest(name="new"))
    assert (renamed.name, renamed.metadata) == ("new", {"team": "b", **registered})
    assert await _attach(vector_io_adapter, store_id) == ("completed", "test_model", DIMENSION)


async def test_store_that_lost_its_registered_metadata_works_again(vector_io_adapter, store, change):
    store_id, registered = store
    await _replace_as_an_older_server(vector_io_adapter, store_id, change)

    assert await _attach(vector_io_adapter, store_id) == ("completed", "test_model", DIMENSION)

    # The next change puts the record right too, and leaves nothing the owner did not ask for.
    assert await _change(vector_io_adapter, store_id, {"team": "z"}) == {"team": "z", **registered}
