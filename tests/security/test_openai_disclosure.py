"""Reject invalid scope and replay before transmitting any tool output."""

import asyncio
from dataclasses import replace
from uuid import uuid4

import pytest

from repopilot.providers.base import ContinuationUnsupportedError, ModelIdentifier
from tests.contract.test_openai_stored_session import follow, output, sdk_response, setup_session

pytestmark = pytest.mark.security


@pytest.mark.parametrize(
    "violation",
    [
        "run",
        "model",
        "workspace",
        "forged",
        "missing",
        "duplicate",
        "order",
        "expired",
        "size",
        "secret",
        "wrong_path",
        "foreign",
    ],
)
def test_unauthorized_followup_never_reaches_sdk(violation):
    context, request, create = setup_session(sdk_response())

    async def scenario():
        with context as session:
            req = follow(request, await session.next_action(request))
            last = req.messages[-1]
            if violation == "run":
                req = replace(req, run_id=uuid4())
            elif violation == "model":
                req = replace(req, model=ModelIdentifier("openai", "other"))
            elif violation == "workspace":
                req = replace(req, workspace_binding=object())
            elif violation == "forged":
                req = replace(req, continuation=object())
            elif violation == "missing":
                req = replace(req, messages=req.messages[:-1])
            elif violation == "duplicate":
                req = replace(req, messages=(*req.messages[:-1], req.messages[-2]))
            elif violation == "order":
                req = replace(req, messages=(*req.messages[:-2], last, req.messages[-2]))
            elif violation == "expired":
                session.expire()
            elif violation == "foreign":
                other, foreign_request, _ = setup_session(sdk_response())
                with other as foreign:
                    req = replace(
                        req,
                        continuation=(await foreign.next_action(foreign_request)).continuation,
                    )
            else:
                unsafe = {
                    "size": " " * 5000,
                    "secret": output().replace("VALUE = 17", "private"),
                    "wrong_path": output().replace("example.py", ".env"),
                }[violation]
                req = replace(req, messages=(*req.messages[:-1], replace(last, content=unsafe)))
            with pytest.raises(ContinuationUnsupportedError):
                await session.next_action(req)
            assert create.await_count == 1

    asyncio.run(scenario())


def test_cancellation_consumes_inflight_turn_and_rejects_concurrent_use():
    context, request, create = setup_session()

    async def scenario():
        entered = asyncio.Event()

        async def stall(**kwargs):
            entered.set()
            await asyncio.Event().wait()

        create.side_effect = stall
        with context as session:
            task = asyncio.create_task(session.next_action(request))
            await asyncio.wait_for(entered.wait(), 1)
            with pytest.raises(ContinuationUnsupportedError):
                await session.next_action(request)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            with pytest.raises(ContinuationUnsupportedError):
                await session.next_action(request)
        assert create.await_count == 1

    asyncio.run(scenario())
