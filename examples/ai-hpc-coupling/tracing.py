"""Write a demo run's OpenTelemetry spans and events to a JSON-lines file.

This is the application's part of tracing: Flowgentic depends on the
OpenTelemetry API only and configures nothing. The runner sets up the SDK,
turns on OpenTelemetry's LangChain instrumentation for model, tool and graph
spans and its OpenAI instrumentation, which adds the server's address to each
model call, and gives RHAPSODY a processor for AsyncFlow's task spans. A
logger provider receives the events, such as acceptance's evaluation results,
which are log records. A span of the application's own holds the run, so the
run is one trace. Every span and event goes to one file, one JSON object per
line.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from opentelemetry import _logs, trace
from opentelemetry.instrumentation.genai.langchain import LangChainInstrumentor
from opentelemetry.instrumentation.genai.openai import OpenAIInstrumentor
from opentelemetry.sdk._logs import LoggerProvider, ReadableLogRecord
from opentelemetry.sdk._logs.export import (
    ConsoleLogRecordExporter,
    SimpleLogRecordProcessor,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor
from radical.asyncflow import WorkflowEngine


def _one_line(item: ReadableSpan | ReadableLogRecord) -> str:
    return item.to_json(indent=None) + "\n"


# --8<-- [start:run-trace]
class RunTrace:
    """The tracing of one run: the application's spans and events, and RHAPSODY's.

    ``span`` is the run's own span, the root of its one trace. ``run_trace()``
    keeps it current while the run lasts, so RHAPSODY's session span, the
    agents' decisions and the campaign's tasks all descend from it.
    """

    def __init__(self, path: Path, service_name: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._file = path.open("w", encoding="utf-8")
        self._exporter = ConsoleSpanExporter(out=self._file, formatter=_one_line)
        self._resource = Resource.create({"service.name": service_name})
        self._provider = TracerProvider(resource=self._resource)
        self._provider.add_span_processor(SimpleSpanProcessor(self._exporter))
        trace.set_tracer_provider(self._provider)
        self._events = LoggerProvider(resource=self._resource)
        self._events.add_log_record_processor(
            SimpleLogRecordProcessor(
                ConsoleLogRecordExporter(out=self._file, formatter=_one_line)
            )
        )
        _logs.set_logger_provider(self._events)
        self._instrumentors = [LangChainInstrumentor(), OpenAIInstrumentor()]
        for instrumentor in self._instrumentors:
            instrumentor.instrument()
        self._telemetry: Any = None
        self.span = self._provider.get_tracer(__name__).start_span(service_name)

    async def attach(self, flow: WorkflowEngine) -> None:
        """Send the engine's task spans to the same file.

        RHAPSODY's TelemetryManager has a provider of its own. Its ``stop()``
        shuts down the processors it was given, so it gets one of its own.
        """
        self._telemetry = await flow.start_telemetry(
            span_processors=[SimpleSpanProcessor(self._exporter)],
            resource=self._resource,
        )

    async def close(self) -> None:
        """Stop RHAPSODY's telemetry, once the engine has shut down, end the
        run's span and flush, even if RHAPSODY's stop fails."""
        try:
            if self._telemetry is not None:
                await self._telemetry.stop()
        finally:
            self.span.end()
            for instrumentor in self._instrumentors:
                instrumentor.uninstrument()
            self._provider.shutdown()
            self._events.shutdown()
            self._file.close()


@asynccontextmanager
async def run_trace(path: Path | None, service_name: str) -> AsyncIterator[
    RunTrace | None
]:
    """Trace a run into ``path``, or do nothing when ``path`` is ``None``."""
    if path is None:
        yield None
        return
    tracing = RunTrace(path, service_name)
    try:
        # Current until the run ends; close() ends it after RHAPSODY's session
        with trace.use_span(tracing.span):
            yield tracing
    finally:
        await tracing.close()
# --8<-- [end:run-trace]
