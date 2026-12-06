# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import pytest
from pydantic import ValidationError

from ogx.core.stack import replace_env_vars
from ogx.providers.inline.responses.builtin.config import BuiltinResponsesImplConfig

_PERSISTENCE = {"responses": {"backend": "sql_default", "table_name": "responses"}}


def test_mcp_tool_settings_default_to_empty():
    config = BuiltinResponsesImplConfig(persistence=_PERSISTENCE)
    assert config.trusted_mcp_url_prefixes == []
    assert config.uncapped_mcp_labels == []


def test_trusted_prefix_resolves_env_var(monkeypatch):
    monkeypatch.setenv("GATEWAY_URL", "http://gateway.svc:8080")
    raw = {"persistence": _PERSISTENCE, "trusted_mcp_url_prefixes": ["${env.GATEWAY_URL}/mcp/"]}
    config = BuiltinResponsesImplConfig(**replace_env_vars(raw))
    assert config.trusted_mcp_url_prefixes == ["http://gateway.svc:8080/mcp/"]


def test_unset_conditional_prefix_is_dropped(monkeypatch):
    monkeypatch.delenv("GATEWAY_URL", raising=False)
    raw = {"persistence": _PERSISTENCE, "trusted_mcp_url_prefixes": ["${env.GATEWAY_URL:+http://gw/mcp/}"]}
    config = BuiltinResponsesImplConfig(**replace_env_vars(raw))
    assert config.trusted_mcp_url_prefixes == []


@pytest.mark.parametrize("prefix", ["/mcp/", "gateway.svc/mcp/", "ftp://gateway.svc/mcp/", "http://gw/mcp/?a=1"])
def test_invalid_trusted_prefix_fails_at_load(prefix):
    with pytest.raises(ValidationError, match="trusted_mcp_url_prefixes"):
        BuiltinResponsesImplConfig(persistence=_PERSISTENCE, trusted_mcp_url_prefixes=[prefix])
