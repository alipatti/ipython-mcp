import asyncio
from unittest.mock import MagicMock

import pytest
from mcp.types import ImageContent, TextContent

from ipython_mcp.server import (
    _parse_message,
    app_lifespan,
    execute,
    inspect_object,
    list_variables,
    reset,
)


@pytest.fixture(scope="module")
def ctx():
    loop = asyncio.new_event_loop()
    lifespan_gen = app_lifespan(None)  # type: ignore
    app_ctx = loop.run_until_complete(lifespan_gen.__aenter__())

    mock_ctx = MagicMock()
    mock_ctx.request_context.lifespan_context = app_ctx

    yield mock_ctx

    loop.run_until_complete(lifespan_gen.__aexit__(None, None, None))
    loop.close()


# --- execute ---


def test_execute_expression(ctx):
    result = execute("1 + 1", ctx)
    assert any("2" == block.text for block in result.content)


def test_execute_print(ctx):
    result = execute('print("hello world")', ctx)
    print(result.content)
    assert any("hello world" in block.text for block in result.content)


def test_execute_error(ctx):
    result = execute("raise ValueError('oops')", ctx)
    assert any("ValueError" in block.text for block in result.content)


def test_execute_multiline(ctx):
    result = execute("x = 5\ny = 3\nx + y", ctx)
    assert any("8" == block.text for block in result.content)


# --- list_variables ---


def test_list_variables_returns_list(ctx):
    result = list_variables(ctx)
    assert isinstance(result, list)


def test_list_variables_after_assignment(ctx):
    execute("my_test_var = 42", ctx)
    result = list_variables(ctx)
    assert "my_test_var" in result


# --- reset ---


def test_reset_clears_namespace(ctx):
    execute("reset_test_var = 99", ctx)
    assert "reset_test_var" in list_variables(ctx)
    reset(ctx)
    assert "reset_test_var" not in list_variables(ctx)


def test_reset_returns_true(ctx):
    result = reset(ctx)
    assert result is True


# --- inspect_object ---


def test_inspect_object_builtin(ctx):
    result = inspect_object("len", ctx)
    assert isinstance(result, str)
    assert len(result) > 0


def test_inspect_object_user_defined(ctx):
    execute(
        "def greet(name: int): \n    '''Says hello.'''\n    return f'hello {name}'", ctx
    )
    result = inspect_object("greet", ctx)
    assert "greet(" in result
    assert "name: int" in result


def test_inspect_object_with_source(ctx):
    execute("def add(a, b):\n    '''Adds two numbers.'''\n    return a + b", ctx)
    result = inspect_object("add", ctx, include_source_code=True)
    assert "add" in result
    assert "a + b" in result


def test_inspect_object_with_long_source(ctx):
    execute("import pytest", ctx)
    result = inspect_object("pytest", ctx, include_source_code=True)
    assert "from _pytest.warning_types import PytestDeprecationWarning" in result


# --- _parse_message ---


def test_parse_message_stream():
    result = _parse_message("stream", {"text": "hello"})
    assert isinstance(result, TextContent)
    assert result.text == "hello"


def test_parse_message_execute_result_text():
    result = _parse_message("execute_result", {"data": {"text/plain": "42"}})
    assert isinstance(result, TextContent)
    assert result.text == "42"


def test_parse_message_display_data_text():
    result = _parse_message("display_data", {"data": {"text/plain": "hi"}})
    assert isinstance(result, TextContent)
    assert result.text == "hi"


def test_parse_message_image_png():
    result = _parse_message("execute_result", {"data": {"image/png": "abc123"}})
    assert isinstance(result, ImageContent)
    assert result.mimeType == "image/png"
    assert result.data == "abc123"


def test_parse_message_image_jpeg():
    result = _parse_message("display_data", {"data": {"image/jpeg": "jpegdata"}})
    assert isinstance(result, ImageContent)
    assert result.mimeType == "image/jpeg"


def test_parse_message_image_preferred_over_text():
    # image/png takes priority over text/plain
    result = _parse_message(
        "execute_result", {"data": {"image/png": "pngdata", "text/plain": "fig"}}
    )
    assert isinstance(result, ImageContent)


def test_parse_message_error():
    result = _parse_message("error", {"traceback": ["Traceback:", "ValueError: oops"]})
    assert isinstance(result, TextContent)
    assert "ValueError" in result.text


def test_parse_message_unknown_returns_none():
    result = _parse_message("execute_input", {"code": "x = 1"})
    assert result is None


def test_parse_message_status_returns_none():
    result = _parse_message("status", {"execution_state": "idle"})
    assert result is None
