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
_RAW = {
    "persistence": _PERSISTENCE,
    "trusted_mcp_url_prefixes": ["${env.OGX_TRUSTED_MCP_URL_PREFIX:=}"],
    "soft_fail_mcp_labels": ["${env.OGX_SOFT_FAIL_MCP_LABEL:=}"],
}


def test_mcp_tool_settings_default_to_empty():
    config = BuiltinResponsesImplConfig(persistence=_PERSISTENCE)
    assert config.trusted_mcp_url_prefixes == []
    assert config.soft_fail_mcp_labels == []


def test_dedicated_env_vars_fill_both_settings(monkeypatch):
    monkeypatch.setenv("OGX_TRUSTED_MCP_URL_PREFIX", "http://gateway.svc:8080/mcp/")
    monkeypatch.setenv("OGX_SOFT_FAIL_MCP_LABEL", "calc")
    config = BuiltinResponsesImplConfig(**replace_env_vars(_RAW))
    assert config.trusted_mcp_url_prefixes == ["http://gateway.svc:8080/mcp/"]
    assert config.soft_fail_mcp_labels == ["calc"]


@pytest.mark.parametrize("value", [None, ""])
def test_unset_or_empty_env_vars_leave_both_settings_off(monkeypatch, value):
    for name in ("OGX_TRUSTED_MCP_URL_PREFIX", "OGX_SOFT_FAIL_MCP_LABEL"):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    config = BuiltinResponsesImplConfig(**replace_env_vars(_RAW))
    assert config.trusted_mcp_url_prefixes == []
    assert config.soft_fail_mcp_labels == []


def test_none_entries_are_dropped():
    config = BuiltinResponsesImplConfig(
        persistence=_PERSISTENCE, trusted_mcp_url_prefixes=[None], soft_fail_mcp_labels=[None, "calc"]
    )
    assert config.trusted_mcp_url_prefixes == []
    assert config.soft_fail_mcp_labels == ["calc"]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("calc", ["calc"]),
        ("calc,medret", ["calc", "medret"]),
        (" calc , medret ,", ["calc", "medret"]),
        (",", []),
    ],
)
def test_soft_fail_label_env_var_takes_a_comma_separated_list(monkeypatch, value, expected):
    monkeypatch.setenv("OGX_SOFT_FAIL_MCP_LABEL", value)
    config = BuiltinResponsesImplConfig(**replace_env_vars(_RAW))
    assert config.soft_fail_mcp_labels == expected


def test_soft_fail_label_entries_are_split_and_merged():
    config = BuiltinResponsesImplConfig(persistence=_PERSISTENCE, soft_fail_mcp_labels=["calc,medret", "docs"])
    assert config.soft_fail_mcp_labels == ["calc", "medret", "docs"]


@pytest.mark.parametrize(
    "prefix",
    [
        "/mcp/",
        "ftp://gateway.svc/mcp/",
        "http://gateway.svc:bad/mcp/",
        "http://user@gateway.svc/mcp/",
        "http://gateway.svc/mcp/../",
        "http://gateway.svc/",
        "http://gateway.svc:8080//mcp/",
        "http://gw/mcp/?a=1",
    ],
)
def test_invalid_trusted_prefix_fails_at_load(prefix):
    with pytest.raises(ValidationError, match="Failed to parse trusted URL prefix"):
        BuiltinResponsesImplConfig(persistence=_PERSISTENCE, trusted_mcp_url_prefixes=[prefix])
