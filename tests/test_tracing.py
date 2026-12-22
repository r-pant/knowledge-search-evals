import pytest

from knowledge_search import tracing


@pytest.fixture
def no_keys(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)


def test_without_keys_the_plain_client_is_used(no_keys):
    client = tracing.openai_client(api_key="unused")
    assert type(client).__module__.startswith("openai")
    with tracing.trace("name", "question") as output:
        output["text"] = "answer"
    tracing.flush()


def test_with_keys_each_question_becomes_a_trace(monkeypatch):
    pytest.importorskip("langfuse")
    from langfuse import Langfuse
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    exporter = InMemorySpanExporter()
    Langfuse(span_exporter=exporter)
    with tracing.trace("answer question", "What is the limit?") as output:
        output["text"] = "10 MiB"
    tracing.flush()
    [span] = exporter.get_finished_spans()
    assert span.name == "answer question"
    assert "10 MiB" in str(dict(span.attributes))
