# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the language parameter in the realtime WebSocket endpoint.

These tests validate protocol parsing and connection state management
without requiring a GPU or running a model server.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from vllm.entrypoints.openai.realtime.connection import RealtimeConnection
from vllm.entrypoints.openai.realtime.protocol import SessionUpdate


def test_session_update_accepts_language():
    """SessionUpdate model should accept an optional language field."""
    event = SessionUpdate(model="test-model", language="en")
    assert event.language == "en"
    assert event.model == "test-model"
    assert event.type == "session.update"


def test_session_update_language_defaults_to_none():
    """SessionUpdate should default language to None when omitted."""
    event = SessionUpdate(model="test-model")
    assert event.language is None


@pytest.mark.asyncio
async def test_connection_stores_language_from_session_update():
    """RealtimeConnection.handle_event should store the language."""
    ws = MagicMock()
    serving = MagicMock()
    serving._is_model_supported = MagicMock(return_value=True)

    conn = RealtimeConnection(websocket=ws, serving=serving)
    assert conn._language is None

    await conn.handle_event(
        {
            "type": "session.update",
            "model": "test-model",
            "language": "zh",
        }
    )
    assert conn._language == "zh"
    assert conn._is_model_validated is True


@pytest.mark.asyncio
async def test_connection_passes_language_to_serving():
    """start_generation should forward language to serving.transcribe_realtime."""
    ws = MagicMock()
    serving = MagicMock()
    serving._is_model_supported = MagicMock(return_value=True)
    serving.transcribe_realtime = MagicMock(
        return_value=AsyncMock(
            __aiter__=AsyncMock(return_value=iter([])),
        )
    )

    conn = RealtimeConnection(websocket=ws, serving=serving)
    conn._is_model_validated = True
    conn._language = "ja"

    with patch.object(conn, "_run_generation", new_callable=AsyncMock):
        await conn.start_generation()

    # Verify transcribe_realtime was called with language kwarg
    serving.transcribe_realtime.assert_called_once()
    _, kwargs = serving.transcribe_realtime.call_args
    assert kwargs["language"] == "ja"
