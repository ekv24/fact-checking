"""Optional, local-only tracing. Instrument explicitly selected data, never clients or headers."""
from contextlib import contextmanager, ExitStack
from functools import lru_cache
import logging
import os
import re
from urllib.parse import urlsplit


log = logging.getLogger(__name__)
DEFAULT_URL = "http://127.0.0.1:3000"
SECRETS = ("NEURALDEEP_API_KEY", "YANDEX_API_KEY", "SVERKA_PASSWORD", "TELEGRAM_API_HASH",
           "LANGFUSE_SECRET_KEY", "LANGFUSE_PUBLIC_KEY")
HIDDEN = "[redacted]"


def redact(value):
    """Also mask credentials repeated inside nested JSON strings or user input."""
    if isinstance(value, dict):
        return {k: HIDDEN if re.search(r"authorization|api[_-]?key|password|secret|access[_-]?token", k, re.I)
                else redact(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [redact(v) for v in value]
    if isinstance(value, str):
        for key in SECRETS:
            secret = os.environ.get(key)
            if secret:
                value = value.replace(secret, HIDDEN)
        return re.sub(r"(?i)([?&](?:access_token|token|key|api_key|signature)=)[^&\s\"]+", r"\1[redacted]", value)
    return value


@lru_cache(maxsize=1)
def _configured(base, public, secret):
    from langfuse import Langfuse
    return Langfuse(base_url=base, public_key=public, secret_key=secret,
                    environment="local", timeout=5, flush_interval=1)


def client():
    if os.getenv("LANGFUSE_TRACING_ENABLED", "").lower() not in ("true", "1"):
        return None
    base = os.getenv("LANGFUSE_BASE_URL", DEFAULT_URL).rstrip("/")
    public = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret = os.getenv("LANGFUSE_SECRET_KEY")
    try:
        parts = urlsplit(base)
        if (parts.scheme not in ("http", "https") or parts.hostname not in ("127.0.0.1", "localhost", "::1")
                or parts.username is not None or parts.path or parts.query or parts.fragment):
            raise ValueError("local address required")
        if not (public and secret):
            raise ValueError("project keys required")
        return _configured(base, public, secret)
    except Exception as exc:
        log.warning("Local Langfuse unavailable (%s)", type(exc).__name__)
        return None


def get_trace(trace_id):
    sdk = client()
    if not sdk:
        raise RuntimeError("Local Langfuse is not configured")
    return sdk.api.trace.get(trace_id)


def flush():
    try:
        sdk = client()
        if sdk:
            sdk.flush()
    except Exception as exc:
        log.warning("Langfuse flush failed (%s)", type(exc).__name__)


class Observation:
    def __init__(self, span=None):
        self.span = span

    @property
    def trace_id(self):
        return self.span.trace_id if self.span else None

    def update(self, **fields):
        if self.span:
            try:
                self.span.update(**redact(fields))
            except Exception as exc:
                log.warning("Langfuse update failed (%s)", type(exc).__name__)


@contextmanager
def observe(name, inputs, kind="tool", **options):
    """Close the SDK context without forwarding exception text or stack frames."""
    stack = ExitStack()
    obs = Observation()
    try:
        sdk = client()
        if sdk:
            obs.span = stack.enter_context(sdk.start_as_current_observation(
                name=name, as_type=kind, input=redact(inputs), **options))
    except Exception as exc:
        log.warning("Langfuse start failed (%s)", type(exc).__name__)
    try:
        yield obs
    except BaseException as exc:
        obs.update(level="ERROR", status_message=type(exc).__name__)
        raise
    finally:
        try:
            stack.close()
        except Exception as exc:
            log.warning("Langfuse finish failed (%s)", type(exc).__name__)
