"""Optional tracing with Langfuse. Without its keys in the environment, nothing is sent."""

import os
from collections.abc import Iterator
from contextlib import contextmanager


def enabled() -> bool:
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))


def openai_client(**options: object):
    """Return an OpenAI client, which records each request when tracing is on."""
    if enabled():
        from langfuse.openai import OpenAI
    else:
        from openai import OpenAI
    return OpenAI(**options)


@contextmanager
def trace(name: str, question: str) -> Iterator[dict]:
    """Group everything done for one question. Values put in the yielded dict are its output."""
    output: dict = {}
    if not enabled():
        yield output
        return
    from langfuse import get_client

    with get_client().start_as_current_observation(name=name, input=question) as span:
        yield output
        span.update(output=output)


def flush() -> None:
    """Send what is left. Needed before a short-lived command exits."""
    if enabled():
        from langfuse import get_client

        get_client().flush()
