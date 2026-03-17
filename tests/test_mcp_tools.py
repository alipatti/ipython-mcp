import asyncio
import re
from unittest.mock import MagicMock

from mcp.types import ImageContent
import pytest

from ipython_mcp.server import (
    ErrorOutput,
    TextOutput,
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
    assert any("2" == block.text for block in result if isinstance(block, TextOutput))


def test_execute_print(ctx):
    result = execute('print("hello world")', ctx)
    assert any(
        "hello world" in block.text for block in result if isinstance(block, TextOutput)
    )


def test_execute_error(ctx):
    result = execute("raise ValueError('oops')", ctx)
    assert any(
        block.name == "ValueError" for block in result if isinstance(block, ErrorOutput)
    )


def test_execute_error_no_ansi(ctx):
    result = execute("raise ValueError('oops')", ctx)
    ansi = re.compile(r"\x1b\[[0-9;]*m")
    for block in result:
        if isinstance(block, ErrorOutput):
            assert not ansi.search(block.name)
            assert not ansi.search(block.value)
            assert not ansi.search(block.traceback)


def test_execute_multiline(ctx):
    result = execute("x = 5\ny = 3\nx + y", ctx)
    assert any("8" == block.text for block in result if isinstance(block, TextOutput))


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
    assert isinstance(result, TextOutput)
    assert result.text == "hello"


def test_parse_message_execute_result_text():
    result = _parse_message("execute_result", {"data": {"text/plain": "42"}})
    assert isinstance(result, TextOutput)
    assert result.text == "42"


def test_parse_message_display_data_text():
    result = _parse_message("display_data", {"data": {"text/plain": "hi"}})
    assert isinstance(result, TextOutput)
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
    result = _parse_message(
        "error",
        {
            "ename": "ValueError",
            "evalue": "oops",
            "traceback": ["Traceback:", "ValueError: oops"],
        },
    )
    assert isinstance(result, ErrorOutput)
    assert result.name == "ValueError"
    assert result.value == "oops"
    assert "ValueError" in result.traceback


def test_parse_message_unknown_returns_none():
    result = _parse_message("execute_input", {"code": "x = 1"})
    assert result is None


def test_parse_message_status_returns_none():
    result = _parse_message("status", {"execution_state": "idle"})
    assert result is None


# --- matplotlib ---


def make_plot():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4, 3), dpi=72)
    ax.plot([1, 2, 3], [4, 5, 6], color="steelblue", linewidth=2)
    ax.set_title("Test Plot")
    return fig


def test_matplotlib_png_matches_ipython(ctx):
    import base64
    import inspect
    import textwrap
    from IPython.core.pylabtools import print_figure
    import matplotlib.pyplot as plt

    plt.switch_backend("agg")
    direct_png = print_figure(make_plot(), "png")

    fn_source = textwrap.dedent(inspect.getsource(make_plot))
    ipy_code = fn_source + "\nmake_plot()\n"

    result = execute(ipy_code, ctx)
    image_output = next((b for b in result if isinstance(b, ImageContent)), None)

    assert image_output, "no image returned from ipython"

    ipy_png = base64.b64decode(image_output.data)
    assert len(ipy_png) > 0
    assert direct_png == ipy_png, "image returned from ipython doesn't match"
