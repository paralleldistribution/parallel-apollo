"""Tests for the LLM gateway: complete(), classified recovery, and fallback."""

import copy
from types import SimpleNamespace

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
import pytest

from artemis.llm.reliability import LLMExhaustedError, LLMPermanentError
from artemis.services import llm as llm_service
from artemis.services.llm import (
    RobustChatModelWrapper,
    acomplete,
    acomplete_structured,
    with_fallback,
)


@pytest.fixture(autouse=True)
def _isolate_gateway_state(monkeypatch, tmp_path):
    llm_service._ENDPOINT_BREAKER._states.clear()
    llm_service._NON_STREAMING_ENDPOINTS.clear()
    monkeypatch.setattr(llm_service, "PAUSE_FILE", tmp_path / ".artemis_paused")
    monkeypatch.setattr(
        llm_service,
        "retry_policy_for",
        lambda category: SimpleNamespace(max_attempts=2, delay_for=lambda attempt: 0.0),
    )
    monkeypatch.setattr(llm_service.settings, "LLM_PAUSE_TIMEOUT_SECONDS", 1.0, raising=False)
    yield
    llm_service._ENDPOINT_BREAKER._states.clear()
    llm_service._NON_STREAMING_ENDPOINTS.clear()


@pytest.mark.asyncio
async def test_mid_stream_failure_retries_without_duplicating_chunks():
    class BreaksMidStream:
        def __init__(self):
            self.astream_calls = 0

        async def astream(self, *args, **kwargs):
            self.astream_calls += 1
            if self.astream_calls == 1:
                yield AIMessageChunk(content="Hello")
                raise RuntimeError("503 service unavailable")
            yield AIMessageChunk(content="Hello")
            yield AIMessageChunk(content=" world")

    base = BreaksMidStream()
    wrapper = RobustChatModelWrapper(base)
    result = await wrapper.complete([])

    assert base.astream_calls == 2
    # The partial first attempt was discarded entirely: no duplicated prefix.
    assert result.content == "Hello world"


@pytest.mark.asyncio
async def test_auth_error_fails_fast_without_retry_or_pause(tmp_path):
    class AuthFails:
        def __init__(self):
            self.astream_calls = 0
            self.ainvoke_calls = 0

        async def astream(self, *args, **kwargs):
            self.astream_calls += 1
            raise RuntimeError("401 unauthorized: invalid api key")
            yield  # pragma: no cover - makes this an async generator

        async def ainvoke(self, *args, **kwargs):
            self.ainvoke_calls += 1
            return AIMessage(content="should never happen")

    base = AuthFails()
    wrapper = RobustChatModelWrapper(base)
    with pytest.raises(LLMPermanentError):
        await wrapper.complete([])

    assert base.astream_calls == 1
    assert base.ainvoke_calls == 0
    assert not llm_service.PAUSE_FILE.exists()


@pytest.mark.asyncio
async def test_stream_unsupported_downgrades_loudly_and_is_remembered():
    class NoStreaming:
        def __init__(self):
            self.astream_calls = 0
            self.ainvoke_calls = 0

        async def astream(self, *args, **kwargs):
            self.astream_calls += 1
            raise NotImplementedError("streaming is not supported")
            yield  # pragma: no cover

        async def ainvoke(self, *args, **kwargs):
            self.ainvoke_calls += 1
            return AIMessage(content="ok")

    base = NoStreaming()
    wrapper = RobustChatModelWrapper(base)

    first = await wrapper.complete([])
    assert first.content == "ok"
    assert wrapper._endpoint_key() in llm_service._NON_STREAMING_ENDPOINTS

    second = await wrapper.complete([])
    assert second.content == "ok"
    # The capability was cached: streaming is not probed again.
    assert base.astream_calls == 1
    assert base.ainvoke_calls == 2


@pytest.mark.asyncio
async def test_exhausted_retries_pause_then_raise_on_deadline():
    class AlwaysUnavailable:
        def __init__(self):
            self.calls = 0

        async def astream(self, *args, **kwargs):
            self.calls += 1
            raise RuntimeError("503 service unavailable")
            yield  # pragma: no cover

    wrapper = RobustChatModelWrapper(AlwaysUnavailable())
    with pytest.raises(LLMExhaustedError):
        await wrapper.complete([])
    # The pause file was written for the pause window, then cleaned up.
    assert not llm_service.PAUSE_FILE.exists()


@pytest.mark.asyncio
async def test_with_fallback_takes_over_without_pausing():
    class AlwaysUnavailable:
        async def astream(self, *args, **kwargs):
            raise RuntimeError("503 service unavailable")
            yield  # pragma: no cover

    wrapper = RobustChatModelWrapper(AlwaysUnavailable())

    async def fallback_call():
        return AIMessage(content="fallback answer")

    result = await with_fallback(
        main_call=lambda: wrapper.complete([]),
        fallback_call=fallback_call,
    )
    assert result.content == "fallback answer"
    # Because a fallback existed, exhaustion handed over instead of pausing.
    assert not llm_service.PAUSE_FILE.exists()


@pytest.mark.asyncio
async def test_with_fallback_refuses_to_hide_bad_requests():
    class CodedError(Exception):
        code = 400

    calls = {"fallback": 0}

    async def main_call():
        raise CodedError("malformed tool schema")

    async def fallback_call():
        calls["fallback"] += 1
        return "hidden bug"

    with pytest.raises(CodedError):
        await with_fallback(main_call=main_call, fallback_call=fallback_call)
    assert calls["fallback"] == 0


@pytest.mark.asyncio
async def test_acomplete_structured_corrective_reask():
    class CorrectsItself:
        def __init__(self):
            self.calls = []

        async def ainvoke(self, messages, **kwargs):
            self.calls.append(messages)
            if len(self.calls) == 1:
                return AIMessage(content="oops, here is prose instead of JSON")
            return AIMessage(content='{"a": 1}')

    base = CorrectsItself()
    result = await acomplete_structured(base, [])
    assert result == {"a": 1}
    assert len(base.calls) == 2
    correction_text = str(base.calls[1][-1].content)
    assert "could not be parsed" in correction_text


@pytest.mark.asyncio
async def test_acomplete_compat_path_for_plain_models():
    class PlainModel:
        async def astream(self, *args, **kwargs):
            yield AIMessageChunk(content="a")
            yield AIMessageChunk(content="b")

    result = await acomplete(PlainModel(), [])
    assert result.content == "ab"

    class InvokeOnly:
        async def ainvoke(self, *args, **kwargs):
            return AIMessage(content="direct")

    result = await acomplete(InvokeOnly(), [])
    assert result.content == "direct"


@pytest.mark.asyncio
async def test_mid_stream_failure_records_stream_reset_payload(monkeypatch):
    recorded_events = []

    def mock_record_event(name, payload, *, status="retrying"):
        recorded_events.append((name, payload, status))

    monkeypatch.setattr(llm_service, "_record_llm_event", mock_record_event)

    class BreaksMidStream:
        def __init__(self):
            self.calls = 0

        async def astream(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                yield AIMessageChunk(content="Partial thoughts...")
                raise RuntimeError("503 high demand spike")
            yield AIMessageChunk(content="Recovered output")

    base = BreaksMidStream()
    wrapper = RobustChatModelWrapper(base)
    result = await wrapper.complete([])

    assert result.content == "Recovered output"
    resets = [e for e in recorded_events if e[0] == "llm_stream_reset"]
    assert len(resets) == 1
    event_name, payload, status = resets[0]
    assert event_name == "llm_stream_reset"
    assert payload["action"] == "discard"
    assert payload["reason"] == "mid_stream_failure"
    assert "stream_exec_id" in payload
    assert "lower API priority" in payload["message"]


class _StructuredStub:
    """A model whose structured runnable replays canned include_raw results."""

    def __init__(self, results):
        self.results = list(results)
        self.include_raw_seen = []
        self.calls = 0

    def with_structured_output(self, schema, **kwargs):
        self.include_raw_seen.append(kwargs.get("include_raw", False))
        include_raw = kwargs.get("include_raw", False)
        stub = self

        class _Runnable:
            async def ainvoke(self, *args, **kwargs):
                stub.calls += 1
                result = stub.results.pop(0)
                return result if include_raw else result["parsed"]

        return _Runnable()


def _metered_ctx():
    from unittest.mock import Mock
    from uuid import uuid4

    engine = Mock()
    engine.current_session_id = uuid4()
    engine.current_step_id = None
    return SimpleNamespace(data_engine=engine)


def _usage_totals(engine):
    return [
        call.kwargs["payload"]["total_tokens"]
        for call in engine.record_trace.call_args_list
        if call.kwargs.get("name") == "llm_usage"
    ]


def _raw(total):
    return AIMessage(
        content="{}",
        usage_metadata={"input_tokens": total - 10, "output_tokens": 10, "total_tokens": total},
    )


@pytest.mark.asyncio
async def test_structured_output_meters_every_attempt_including_unparseable():
    from langchain_core.exceptions import OutputParserException

    from artemis.services.token_meter import get_meter

    ctx = _metered_ctx()
    get_meter(ctx.data_engine.current_session_id).last_prompt_tokens = 42
    parsed = {"found": True}
    base = _StructuredStub(
        [
            {"raw": _raw(500), "parsed": None, "parsing_error": OutputParserException("bad json")},
            {"raw": _raw(600), "parsed": parsed, "parsing_error": None},
        ]
    )
    structured = RobustChatModelWrapper(base, ctx).with_structured_output(dict)

    result = await structured.ainvoke([])

    assert result == parsed
    assert base.calls == 2
    assert _usage_totals(ctx.data_engine) == [500, 600]
    assert get_meter(ctx.data_engine.current_session_id).last_prompt_tokens == 42


@pytest.mark.asyncio
async def test_structured_output_keeps_include_raw_for_callers_that_ask():
    ctx = _metered_ctx()
    answer = {"raw": _raw(300), "parsed": {"ok": True}, "parsing_error": None}
    structured = RobustChatModelWrapper(_StructuredStub([answer]), ctx).with_structured_output(
        dict, include_raw=True
    )

    assert await structured.ainvoke([]) is answer
    assert _usage_totals(ctx.data_engine) == [300]


def test_structured_output_refuses_paths_that_would_return_the_raw_dict():
    from artemis.llm.fake_model import FakeChatModel

    structured = RobustChatModelWrapper(FakeChatModel()).with_structured_output(dict)

    with pytest.raises(NotImplementedError):
        structured | (lambda value: value)
    with pytest.raises(NotImplementedError):
        structured.invoke([])
    # Absent, not broken: hasattr, getattr defaults and copying keep working.
    for name in (
        "stream",
        "batch_as_completed",
        "abatch_as_completed",
        "astream_events",
        "transform",
        "with_fallbacks",
    ):
        assert not hasattr(structured, name)
    assert copy.deepcopy(structured).structured == "parsed"
    # Plain attributes still read through.
    assert structured.bound_tool_names == []


def test_sync_invoke_meters_like_ainvoke():
    from artemis.llm.fake_model import FakeChatModel

    ctx = _metered_ctx()

    RobustChatModelWrapper(FakeChatModel(), ctx).invoke([HumanMessage(content="go")])

    assert _usage_totals(ctx.data_engine) == [2]


@pytest.mark.asyncio
async def test_structured_output_passes_through_a_model_that_ignores_include_raw():
    from artemis.llm.fake_model import FakeChatModel

    ctx = _metered_ctx()
    structured = RobustChatModelWrapper(FakeChatModel(), ctx).with_structured_output(dict)

    result = await structured.ainvoke([HumanMessage(content="go")])

    assert isinstance(result, AIMessage)
    assert _usage_totals(ctx.data_engine) == [2]
