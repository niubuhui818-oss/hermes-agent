"""审批提醒（静音修复 + 催办）本地验收测试。

用户诉求（2026-10-21）：审批卡片弹出时要响铃/震动，并在未处理时持续催办。
根因：按钮卡片发送时 metadata 未带 is_approval_prompt，Telegram "important" 模式
把它标成 disable_notification=True（静音），超时后静默失败。
"""
from __future__ import annotations

import asyncio
import types

import pytest

from gateway.run_turn_runner import TurnRunner
from plugins.platforms.telegram.adapter import TelegramAdapter


def _tg_adapter() -> TelegramAdapter:
    a = TelegramAdapter.__new__(TelegramAdapter)
    a._notifications_mode = "important"
    return a


def test_approval_card_is_not_muted_with_flag():
    a = _tg_adapter()
    assert a._notification_kwargs({"thread_id": "60845"}) == {"disable_notification": True}
    assert a._notification_kwargs({"thread_id": "60845", "is_approval_prompt": True}) == {}


def test_approval_card_metadata_carries_flag(monkeypatch):
    """the button card must ship is_approval_prompt (and never notify).

    2026-10-27 适配 v0.22.5：上游把审批发送逻辑从 `_approval_notify_sync`
    拆到了新增的 `_render_approval_sync`（notify 只负责 generation 校验与注册）。
    真正的 `send_exec_approval(` 调用点因此搬家，测试目标随之改为 `_render_approval_sync`。
    """
    import inspect
    src = inspect.getsource(TurnRunner._render_approval_sync)
    card = src.split("send_exec_approval(", 1)[1].split("**flags", 1)[0]
    assert '"is_approval_prompt": True' in card
    assert '"notify": True' not in card


class _FakeAdapter:
    def __init__(self):
        self.sent: list[dict] = []

    async def send(self, chat_id, text, metadata=None):
        self.sent.append({"chat_id": chat_id, "text": text, "metadata": dict(metadata or {})})
        return types.SimpleNamespace(success=True, message_id=1)


class _Ctx:
    _status_chat_id = "chat-1"
    _status_thread_metadata = {"thread_id": "60845"}
    session_key = "agent:main:telegram:dm:1:60845"

    def __init__(self):
        self._status_adapter = _FakeAdapter()


class _Stub:
    _start_approval_nag = TurnRunner._start_approval_nag

    def __init__(self):
        self._ctx = _Ctx()
        self._approval_nag_thread = None

    def _schedule(self, coro, label):  # the nag must NOT go through this (it may block)
        raise AssertionError("nag must not use _schedule")


@pytest.mark.asyncio
async def _run_nag(monkeypatch, pending_checks: int, timeout: float):
    """Drive the nag loop with fake sleeps; returns the messages it sent."""
    import approval.gate as approval_mod  # v0.23.6 moved the gate out of tools.approval

    state = {"n": pending_checks}

    def fake_list(session_key):
        state["n"] -= 1
        return [{"command": "x"}] if state["n"] >= 0 else []

    monkeypatch.setattr(approval_mod, "list_gateway_approvals", fake_list)

    real_sleep = asyncio.sleep

    async def fast_sleep(_s):
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", fast_sleep)
    stub = _Stub()
    stub._start_approval_nag({"timeout": timeout}, "sudo iptables -I INPUT 1 -j DROP")
    thread = stub._approval_nag_thread
    if thread is not None:
        for _ in range(100):
            await asyncio.sleep(0)
        thread.join(5)
        assert not thread.is_alive(), "nag thread must finish inside the budget"
    return stub._ctx._status_adapter.sent


def test_nag_repeats_then_stops(monkeypatch):
    sent = asyncio.run(_run_nag(monkeypatch, pending_checks=3, timeout=180))
    # pending for calls 3,2,1 then empty -> exactly 3 reminders, no more after approval
    assert len(sent) == 3, f"expected 3 reminders, got {len(sent)}"
    body = sent[0]["text"]
    assert "批准" in body or "approve" in body
    for m in sent:
        assert m["metadata"].get("is_approval_prompt") is True, "reminder would be muted"
        assert not m["metadata"].get("notify"), "notify makes A2A read it as the final reply"


def test_nag_stops_at_budget(monkeypatch):
    sent = asyncio.run(_run_nag(monkeypatch, pending_checks=99, timeout=0.0))
    assert sent == [], "must not nag past the approval budget"
