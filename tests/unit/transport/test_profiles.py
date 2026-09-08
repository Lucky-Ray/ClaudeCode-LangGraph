"""Tests for TransportProfile ABC and TransportRegistry."""

from __future__ import annotations

import pytest

from cc.events import HarnessEvent, EventKind
from cc.transport.profile import (
    A2ATransportProfile,
    BaseInvokerTransportProfile,
    CliTransportProfile,
    ContextBuildResult,
    EmbeddedTransportProfile,
    GenericTransportProfile,
    McpTransportProfile,
    TransportProfile,
    TransportRegistry,
    WebSocketTransportProfile,
    build_default_transport_registry,
)


# --- TransportRegistry tests ---


class TestTransportRegistry:
    def test_register_and_get(self):
        registry = TransportRegistry()
        profile = GenericTransportProfile()
        registry.register(profile)
        assert registry.get("generic") is profile

    def test_list_kinds(self):
        registry = TransportRegistry()
        registry.register(GenericTransportProfile())
        registry.register(CliTransportProfile())
        assert registry.list_kinds() == ["cli", "generic"]

    def test_duplicate_kind_raises(self):
        registry = TransportRegistry()
        registry.register(GenericTransportProfile())
        with pytest.raises(ValueError, match="duplicate"):
            registry.register(GenericTransportProfile())

    def test_unknown_kind_raises(self):
        registry = TransportRegistry()
        with pytest.raises(ValueError, match="unknown"):
            registry.get("nonexistent")

    def test_external_cannot_override_builtin(self):
        registry = TransportRegistry()
        registry.register(GenericTransportProfile())
        override = GenericTransportProfile()
        with pytest.raises(ValueError, match="cannot override built-in"):
            registry.register(override, external=True)

    def test_invalid_profile_type(self):
        registry = TransportRegistry()
        with pytest.raises(TypeError, match="must be a TransportProfile"):
            registry.register("not_a_profile")  # type: ignore

    def test_empty_kind_profile(self):
        class EmptyKind(TransportProfile):
            kind = ""
            force_sse = False
            is_builtin = False

            async def build_context(self, request, body):
                return ContextBuildResult()

            async def build_stream(self, ctx, handler):
                return
                yield

            async def render_response(self, events, **kw):
                return None

            def validate_event(self, event):
                pass

        registry = TransportRegistry()
        with pytest.raises(ValueError, match="non-empty string"):
            registry.register(EmptyKind())

    def test_extend_multiple(self):
        registry = TransportRegistry()
        registry.extend([
            GenericTransportProfile(),
            CliTransportProfile(),
        ])
        assert registry.get("generic") is not None
        assert registry.get("cli") is not None


class TestBuildDefaultRegistry:
    def test_default_has_all_builtins(self):
        registry = build_default_transport_registry()
        kinds = registry.list_kinds()
        assert "generic" in kinds
        assert "cli" in kinds
        assert "websocket" in kinds
        assert "a2a" in kinds
        assert "mcp" in kinds
        assert "embedded" in kinds

    def test_default_has_six_profiles(self):
        registry = build_default_transport_registry()
        assert len(registry.list_kinds()) == 6


# --- Profile validate_event tests ---


class TestGenericProfileValidate:
    def test_accepts_harness_event(self):
        profile = GenericTransportProfile()
        event = HarnessEvent.text_delta("hello")
        profile.validate_event(event)  # should not raise

    def test_rejects_non_harness_event(self):
        profile = GenericTransportProfile()
        with pytest.raises(TypeError, match="HarnessEvent"):
            profile.validate_event("not_an_event")  # type: ignore


class TestCliProfileValidate:
    def test_accepts_harness_event(self):
        profile = CliTransportProfile()
        profile.validate_event(HarnessEvent.text_delta("x"))

    def test_rejects_non_harness_event(self):
        profile = CliTransportProfile()
        with pytest.raises(TypeError):
            profile.validate_event(42)  # type: ignore


class TestA2AProfileValidate:
    def test_accepts_harness_event(self):
        profile = A2ATransportProfile()
        profile.validate_event(HarnessEvent.tool_start("bash", "1", {}))

    def test_rejects_non_harness_event(self):
        profile = A2ATransportProfile()
        with pytest.raises(TypeError):
            profile.validate_event({"kind": "text_delta"})  # type: ignore


class TestWebSocketProfileValidate:
    def test_accepts_harness_event(self):
        profile = WebSocketTransportProfile()
        profile.validate_event(HarnessEvent.error("fail"))

    def test_rejects_non_harness_event(self):
        profile = WebSocketTransportProfile()
        with pytest.raises(TypeError):
            profile.validate_event(None)  # type: ignore


class TestMcpProfileValidate:
    def test_accepts_harness_event(self):
        profile = McpTransportProfile()
        profile.validate_event(HarnessEvent.turn_complete("end_turn"))

    def test_rejects_non_harness_event(self):
        profile = McpTransportProfile()
        with pytest.raises(TypeError):
            profile.validate_event([1, 2])  # type: ignore


class TestEmbeddedProfileValidate:
    def test_accepts_harness_event(self):
        profile = EmbeddedTransportProfile()
        profile.validate_event(HarnessEvent.compact_occurred("summary"))

    def test_rejects_non_harness_event(self):
        profile = EmbeddedTransportProfile()
        with pytest.raises(TypeError):
            profile.validate_event(b"bytes")  # type: ignore


# --- build_context tests ---


class TestGenericProfileBuildContext:
    @pytest.mark.asyncio
    async def test_parses_body_dict(self):
        profile = GenericTransportProfile()
        result = await profile.build_context(
            request=None,
            body={"session_id": "s1", "message": "hello", "task_id": "t1"},
        )
        assert result.session_id == "s1"
        assert result.context["message"] == "hello"
        assert result.context["task_id"] == "t1"

    @pytest.mark.asyncio
    async def test_empty_body(self):
        profile = GenericTransportProfile()
        result = await profile.build_context(request=None, body={})
        assert result.session_id is None
        assert result.context["message"] is None


class TestCliProfileBuildContext:
    @pytest.mark.asyncio
    async def test_string_body(self):
        profile = CliTransportProfile()
        result = await profile.build_context(request=None, body="hello")
        assert result.context["message"] == "hello"

    @pytest.mark.asyncio
    async def test_dict_body(self):
        profile = CliTransportProfile()
        result = await profile.build_context(request=None, body={"message": "hi"})
        assert result.context["message"] == "{'message': 'hi'}"


class TestA2AProfileBuildContext:
    @pytest.mark.asyncio
    async def test_parses_task_request(self):
        profile = A2ATransportProfile()
        result = await profile.build_context(
            request=None,
            body={"id": "task-1", "message": {"parts": [{"text": "hello"}]}},
        )
        assert result.session_id == "task-1"
        assert result.context["task_id"] == "task-1"


class TestEmbeddedProfileBuildContext:
    @pytest.mark.asyncio
    async def test_string_request(self):
        profile = EmbeddedTransportProfile()
        result = await profile.build_context(request="hello world", body=None)
        assert result.context["message"] == "hello world"


# --- Profile property tests ---


class TestProfileProperties:
    def test_generic_properties(self):
        p = GenericTransportProfile()
        assert p.kind == "generic"
        assert p.force_sse is False
        assert p.is_builtin is True

    def test_a2a_properties(self):
        p = A2ATransportProfile()
        assert p.kind == "a2a"
        assert p.force_sse is True
        assert p.is_builtin is True

    def test_cli_properties(self):
        p = CliTransportProfile()
        assert p.kind == "cli"
        assert p.force_sse is False
        assert p.is_builtin is True

    def test_ws_properties(self):
        p = WebSocketTransportProfile()
        assert p.kind == "websocket"
        assert p.is_builtin is True

    def test_mcp_properties(self):
        p = McpTransportProfile()
        assert p.kind == "mcp"
        assert p.is_builtin is True

    def test_embedded_properties(self):
        p = EmbeddedTransportProfile()
        assert p.kind == "embedded"
        assert p.is_builtin is True


# --- ContextBuildResult tests ---


class TestContextBuildResult:
    def test_default_result(self):
        result = ContextBuildResult()
        assert result.context is None
        assert result.session_id is None
        assert result.error_response is None

    def test_with_context(self):
        result = ContextBuildResult(context={"msg": "hi"}, session_id="s1")
        assert result.context["msg"] == "hi"
        assert result.session_id == "s1"