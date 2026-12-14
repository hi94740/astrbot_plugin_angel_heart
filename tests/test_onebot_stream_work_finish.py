"""OneBot STREAMING_FINISH releases only the originating live AngelHeart work."""

from enum import Enum, auto
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from astrbot.core.message.components import Plain
from astrbot_plugin_angel_heart.core.work_ledger import WorkLedger
from astrbot_plugin_angel_heart.main import AngelHeartPlugin


class ResultContentType(Enum):
    STREAMING_RESULT = auto()
    STREAMING_FINISH = auto()
    LLM_RESULT = auto()


def make_turn(content_type, *, sent=True, text="完成", work_id="work", platform="aiocqhttp"):
    plugin = object.__new__(AngelHeartPlugin)

    class Runtime:
        async def run(self, event, fn, *, owns_pipeline=False):
            return await fn()

    plugin._runtime_tasks = Runtime()
    clock = [1000]
    ledger = WorkLedger(time_func=lambda: clock[0])
    ledger.start_work(
        chat_id="group", work_id="work", trigger_message_id="test",
        trigger_summary="test", kind="assistant",
    )
    plugin.angel_context = NS(work_ledger=ledger)
    plugin._is_upstream_command_event = lambda _: True
    result = NS(chain=[Plain(text=text)], result_content_type=content_type)
    event = NS(
        unified_msg_origin="group", get_result=lambda: result, _has_send_oper=sent,
        get_extra=lambda key, default="": work_id if key == "angelheart_work_id" else default,
        get_platform_name=lambda: platform,
    )
    return plugin, ledger, event, result, clock


@pytest.mark.asyncio
async def test_finish_releases_immediately_and_only_once():
    plugin, ledger, event, result, clock = make_turn(ResultContentType.STREAMING_FINISH)
    await plugin.strip_markdown_on_decorating_result(event)
    assert not ledger.get_active_works("group")
    row = ledger.get_recent_works("group")[0]
    assert row.status == "done"
    old_end = row.ended_at
    clock[0] += 2
    await plugin.strip_markdown_on_decorating_result(event)
    assert row.ended_at == old_end
    assert event.get_result() is result and result.chain[0].text == "完成"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "kwargs"),
    [
        (ResultContentType.STREAMING_RESULT, {}),
        (ResultContentType.LLM_RESULT, {}),
        (ResultContentType.STREAMING_FINISH, {"sent": False}),
        (ResultContentType.STREAMING_FINISH, {"text": " "}),
        (ResultContentType.STREAMING_FINISH, {"work_id": ""}),
        (ResultContentType.STREAMING_FINISH, {"work_id": "unrelated"}),
        (ResultContentType.STREAMING_FINISH, {"platform": "webchat"}),
    ],
)
async def test_nonterminal_or_unassociated_event_keeps_work(kind, kwargs):
    plugin, ledger, event, _, _ = make_turn(kind, **kwargs)
    await plugin.strip_markdown_on_decorating_result(event)
    assert [x.work_id for x in ledger.get_active_works("group")] == ["work"]


@pytest.mark.asyncio
async def test_preserves_earlier_terminal_status():
    plugin, ledger, event, _, _ = make_turn(ResultContentType.STREAMING_FINISH)
    row = ledger.complete_work("group", "work", status="failed", result_summary="stop")
    await plugin.strip_markdown_on_decorating_result(event)
    assert row.status == "failed" and row.result_summary == "stop"


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["buffered", "realtime_segmenting"])
async def test_deployed_onebot_pipeline_sends_once_then_releases(monkeypatch, strategy):
    pytest.importorskip("astrbot.core.pipeline.respond.stage")
    from astrbot.core.message.message_event_result import (
        MessageChain, MessageEventResult, ResultContentType,
    )
    from astrbot.core.pipeline.context import PipelineContext
    from astrbot.core.pipeline.respond import stage as respond
    from astrbot.core.platform.astrbot_message import AstrBotMessage, Group, MessageMember
    from astrbot.core.platform.message_type import MessageType
    from astrbot.core.platform.platform_metadata import PlatformMetadata
    from astrbot.core.platform.sources.aiocqhttp.aiocqhttp_message_event import (
        AiocqhttpMessageEvent,
    )
    from astrbot.core.utils.metrics import Metric

    monkeypatch.setattr(Metric, "upload", AsyncMock())
    sent_hook = AsyncMock(return_value=False)
    monkeypatch.setattr(respond, "call_event_hook", sent_hook)
    stage = respond.RespondStage()
    await stage.initialize(PipelineContext({
        "platform_settings": {
            "reply_with_mention": False, "reply_with_quote": False,
            "segmented_reply": {"enable": False, "only_llm_result": False,
                                "interval_method": "random", "log_base": 2},
        },
        "provider_settings": {"unsupported_streaming_strategy": strategy},
    }, None, "test"))

    message = AstrBotMessage()
    message.type = MessageType.GROUP_MESSAGE
    message.group = Group(group_id="123")
    message.sender = MessageMember(user_id="12345", nickname="Test")
    message.self_id = "test-bot"
    message.session_id = "123"
    message.message_id = "test-message"
    message.message = []
    message.message_str = ""
    message.raw_message = None
    bot = NS(send_group_msg=AsyncMock())
    event = AiocqhttpMessageEvent(
        "", message, PlatformMetadata("aiocqhttp", "test", "test"), "123", bot,
    )
    event.set_extra("angelheart_work_id", "work")
    plugin, ledger, _, _, _ = make_turn(ResultContentType.STREAMING_FINISH)
    room = event.unified_msg_origin
    ledger.start_work(chat_id=room, work_id="work", trigger_message_id="test",
                      trigger_summary="test", kind="assistant")

    async def stream():
        yield MessageChain().message("完成")

    event.set_result(MessageEventResult(
        result_content_type=ResultContentType.STREAMING_RESULT,
        async_stream=stream(),
    ))
    await stage.process(event)
    assert bot.send_group_msg.await_count == 1
    sent_hook.assert_not_awaited()
    assert len(ledger.get_active_works(room)) == 1

    event.set_result(MessageEventResult(
        chain=[Plain(text="完成")],
        result_content_type=ResultContentType.STREAMING_FINISH,
    ))
    await plugin.strip_markdown_on_decorating_result(event)
    await stage.process(event)
    assert not ledger.get_active_works(room)
    assert bot.send_group_msg.await_count == 1
