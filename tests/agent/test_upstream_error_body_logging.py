"""An upstream error body must reach errors.log even when ``str(exc)`` does not carry it.

Regression guard for the 2026-10-03 OpenRouter outage: the provider's error arrived *inside* a
200 SSE stream, so openai 1.x raised ``APIError("JSON error injected into SSE stream", body=...)``
and the only copy of the cause (upstream provider name, quota/rate-limit text) sat unread in
``exc.body`` while errors.log showed the parser artifact.
"""
import logging

from agent.api_error_summary import describe_upstream_error_body
from agent.turn_recovery import log_api_error_attempt

OPENROUTER_200_INSTREAM = {
    "message": "Provider returned error",
    "code": 429,
    "metadata": {"provider_name": "Stealth", "raw": "Rate limit exceeded: free-models-per-day"},
}


class Sdk1xApiError(Exception):
    """Mimics openai 1.x ``APIError``: body is an attribute, ``str()`` is the literal message."""

    def __init__(self, message, *, body=None, response=None):
        super().__init__(message)
        self.body = body
        if response is not None:
            self.response = response


class StubAgent:
    log_prefix = ""
    provider = "openrouter"
    base_url = "https://openrouter.ai/api/v1"
    model = "stealth/space-bunny-alpha"
    verbose_logging = False

    def _client_log_context(self):
        return "provider=openrouter model=stealth/space-bunny-alpha"

    def _summarize_api_error(self, error):
        return f"{type(error).__name__}: {error}"

    def _buffer_vprint(self, *_a, **_k):
        pass

    def _vprint(self, *_a, **_k):
        pass

    def _is_openrouter_url(self):
        return True


def _attempt(caplog, error, **overrides):
    kwargs = dict(retry_count=1, max_retries=3, status_code=None, elapsed_time=2.8,
                  api_messages=[{"role": "user", "content": "x"}], approx_tokens=100)
    kwargs.update(overrides)
    with caplog.at_level(logging.WARNING):
        log_api_error_attempt(StubAgent(), error, **kwargs)
    return "\n".join(r.getMessage() for r in caplog.records)


# --- the attempt line carries the upstream truth -------------------------------------------------

def test_attempt_line_logs_upstream_body(caplog):
    line = _attempt(caplog, Sdk1xApiError("JSON error injected into SSE stream", body=OPENROUTER_200_INSTREAM))
    assert "upstream=" in line
    assert "Provider returned error" in line
    assert "Stealth" in line and "free-models-per-day" in line


def test_attempt_line_unchanged_without_body(caplog):
    line = _attempt(caplog, RuntimeError("plain failure"))
    assert "upstream=" not in line
    assert "plain failure" in line


# --- the helper itself ---------------------------------------------------------------------------

def test_body_dict_serialised():
    out = describe_upstream_error_body(Sdk1xApiError("t", body=OPENROUTER_200_INSTREAM))
    assert "Provider returned error" in out and "Stealth" in out
    assert "\n" not in out  # one log line, always


def test_response_text_fallback():
    err = Sdk1xApiError("boom", response=type("R", (), {"text": "HTTP 429 rate limited"})())
    assert describe_upstream_error_body(err) == "HTTP 429 rate limited"


def test_body_found_on_cause_chain():
    inner = Sdk1xApiError("inner", body={"detail": "quota exhausted"})
    outer = RuntimeError("wrapper")
    outer.__cause__ = inner
    assert "quota exhausted" in describe_upstream_error_body(outer)


def test_no_body_returns_empty_string():
    assert describe_upstream_error_body(RuntimeError("plain")) == ""


def test_long_body_truncated():
    err = Sdk1xApiError("t", body={"raw": "z" * 900})
    out = describe_upstream_error_body(err, limit=100)
    full = describe_upstream_error_body(err, limit=10_000)
    assert out.startswith('{"raw": "zzz')
    assert f"… (+{len(full) - 100} chars)" in out  # the overflow figure is the real one


def test_credentials_redacted():
    key = "sk-" + "A1b2C3d4" * 6
    out = describe_upstream_error_body(Sdk1xApiError("t", body={"api_key": key, "message": "x"}))
    assert key not in out
