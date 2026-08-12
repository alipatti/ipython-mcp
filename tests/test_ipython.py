import asyncio
from unittest.mock import MagicMock

import pytest
from mcp.types import ImageContent

from repl_mcp.ipython import (
    IPythonError,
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
    """Return the value of the final statement."""
    assert execute("1 + 1", ctx) == ["2"]


def test_execute_print(ctx):
    """Capture stdout."""
    assert execute('print("hello world")', ctx) == ["hello world\n"]


def test_execute_no_output(ctx):
    """Return nothing for a cell that produces no output."""
    assert execute("x = 1", ctx) == []


def test_execute_print_and_expression(ctx):
    """Keep printed output alongside the final statement's value."""
    result = execute('print("hello")\n41 + 1', ctx)
    assert result == ["hello\n", "42"]


def test_execute_stderr_is_labelled(ctx):
    """Distinguish stderr from stdout."""
    result = execute('import sys\nsys.stderr.write("uh oh")', ctx)
    assert "stderr:\nuh oh" in result


def test_execute_error(ctx):
    with pytest.raises(IPythonError):
        execute("raise ValueError('oops')", ctx)


def test_execute_error_with_trailing_code(ctx):
    with pytest.raises(IPythonError):
        execute("raise ValueError('oops')\nprint('after error')", ctx)


def test_execute_error_keeps_preceding_output(ctx):
    """Report output produced before the error alongside the traceback."""
    with pytest.raises(IPythonError, match="before the crash"):
        execute("print('before the crash')\nraise ValueError('oops')", ctx)


def test_execute_after_error_is_clean(ctx):
    """Leave the iopub queue drained so the next execution is unaffected."""
    with pytest.raises(IPythonError):
        execute("raise ValueError('oops')", ctx)

    assert execute("'still here'", ctx) == ["'still here'"]


def test_execute_multiline(ctx):
    assert execute("x = 5\ny = 3\nx + y", ctx) == ["8"]


def test_execute_multiple_outputs(ctx):
    """Return every displayed output, in order."""
    result = execute(
        "from IPython.display import display\ndisplay('hello')\ndisplay('world')", ctx
    )

    assert result == ["'hello'", "'world'"]


# --- list_variables ---


def test_list_variables_returns_list(ctx):
    """Return a list even when the namespace is empty."""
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


# --- matplotlib ---


def only_image(outputs: list) -> ImageContent:
    """Pull the single image out of a cell's outputs."""
    images = [o for o in outputs if isinstance(o, ImageContent)]
    assert len(images) == 1, f"expected one image, got outputs: {outputs}"

    return images[0]


def test_display_error_is_reported(ctx):
    """Surface a traceback raised while formatting the final statement."""
    code = (
        "class Boom:\n"
        "    def _repr_png_(self):\n"
        "        raise RuntimeError('cannot render')\n"
        "Boom()"
    )

    with pytest.raises(IPythonError, match="cannot render"):
        execute(code, ctx)


def make_plotnine_plot():
    from plotnine import aes, geom_point, ggplot
    from plotnine.data import mpg

    return ggplot(mpg, aes("displ", "hwy")) + geom_point()


def test_plotnine_png_matches_ipython(ctx):
    import base64
    import inspect
    import textwrap

    import matplotlib
    import matplotlib.pyplot as plt

    plt.switch_backend("agg")
    matplotlib.rcParams["figure.dpi"] = 72
    direct_png = make_plotnine_plot()._repr_mimebundle_()[0]["image/png"]

    fn_source = textwrap.dedent(inspect.getsource(make_plotnine_plot))
    ipy_code = fn_source + "\nmake_plotnine_plot()\n"

    image = only_image(execute(ipy_code, ctx))

    ipy_png = base64.b64decode(image.data)
    assert len(ipy_png) > 0
    assert len(direct_png) == len(ipy_png)
    assert direct_png == ipy_png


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

    import matplotlib.pyplot as plt
    from IPython.core.pylabtools import print_figure

    plt.switch_backend("agg")
    direct_png: bytes = print_figure(make_plot(), "png")  # type: ignore

    fn_source = textwrap.dedent(inspect.getsource(make_plot))
    ipy_code = fn_source + "\nmake_plot()\n"

    image = only_image(execute(ipy_code, ctx))

    ipy_png = base64.b64decode(image.data)
    assert len(ipy_png) > 0
    assert len(direct_png) == len(ipy_png)
    assert direct_png == ipy_png
