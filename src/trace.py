"""Optional constrained-decoding trace and HTML visualization."""

import html
import json
from pathlib import Path
from typing import List

from pydantic import BaseModel, Field


class TraceEvent(BaseModel):
    """One constrained token selection."""

    prefix: str
    allowed_count: int
    chosen_token: str
    chosen_token_id: int


class TraceRecorder(BaseModel):
    """Collect trace events for console and HTML output."""

    events: List[TraceEvent] = Field(default_factory=list)

    def record(
        self,
        prefix: str,
        allowed_count: int,
        token: str,
        token_id: int,
    ) -> None:
        """Append and print one constrained choice."""
        event = TraceEvent(
            prefix=prefix,
            allowed_count=allowed_count,
            chosen_token=token,
            chosen_token_id=token_id,
        )
        self.events.append(event)

    def terminal(self) -> str:
        """Render a concise terminal trace."""
        lines = [
            f"{index:04d} allowed={event.allowed_count:04d} "
            f"id={event.chosen_token_id} token={event.chosen_token!r}"
            for index, event in enumerate(self.events, start=1)
        ]
        return "\n".join(lines)

    def write_html(self, path: Path) -> None:
        """Write a self-contained visualization."""
        rows = "".join(
            "<tr>"
            f"<td>{index}</td>"
            f"<td>{html.escape(event.prefix)}</td>"
            f"<td>{event.allowed_count}</td>"
            f"<td>{event.chosen_token_id}</td>"
            f"<td>{html.escape(event.chosen_token)}</td>"
            "</tr>"
            for index, event in enumerate(self.events, start=1)
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        document = (
            "<!doctype html><meta charset='utf-8'>"
            "<title>Call Me Maybe trace</title>"
            "<style>table{border-collapse:collapse}td,th{border:1px solid "
            "#999;padding:4px}body{font-family:monospace}</style>"
            "<h1>Constrained decoding trace</h1>"
            "<table><tr><th>#</th><th>prefix</th><th>allowed</th>"
            "<th>token id</th><th>chosen token</th></tr>"
            f"{rows}</table>"
            f"<script type='application/json'>"
            f"{json.dumps([event.model_dump() for event in self.events])}"
            "</script>"
        )
        path.write_text(document, encoding="utf-8")
