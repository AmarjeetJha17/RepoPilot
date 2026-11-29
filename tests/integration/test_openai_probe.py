"""Linux workspace and dispatcher with a fake Responses transport."""

import asyncio
import json
import sys
from unittest.mock import AsyncMock, MagicMock

import pytest
from scripts.verify_openai_continuation import CONTENT, probe

from repopilot.providers.adapters.openai import OpenAIModelProvider
from tests.contract.test_openai_stored_session import MODEL, sdk_response

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(sys.platform != "linux", reason="Linux staging workspace"),
]


@pytest.mark.parametrize(
    "path,expected", [("example.py", "continuation_observed"), (".env", "policy_denied")]
)
def test_fixture_probe_uses_actual_authorized_read(path, expected):
    first = sdk_response(calls=("fixture_call",))
    first.output[1].arguments = json.dumps({"path": path})
    client = MagicMock()
    create = AsyncMock(side_effect=[first, sdk_response(previous="resp_one", final=True)])
    client.with_options.return_value.responses.create = create
    result = asyncio.run(probe(OpenAIModelProvider(client=client), MODEL.model_id))
    assert result == expected
    if path == ".env":
        assert create.await_count == 1
    else:
        [item] = create.await_args_list[1].kwargs["input"]
        assert item["call_id"] == "fixture_call"
        assert json.loads(item["output"])["payload"]["text"].encode() == CONTENT
