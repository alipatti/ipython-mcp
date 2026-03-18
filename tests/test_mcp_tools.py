import asyncio
from unittest.mock import MagicMock

from mcp.types import ImageContent
import pytest

from ipython_mcp.server import (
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
    result = execute("1 + 1", ctx)
    assert "2" == result


def test_execute_print(ctx):
    result = execute('print("hello world")', ctx)
    assert "hello world" in result


def test_execute_error(ctx):
    with pytest.raises(IPythonError):
        execute("raise ValueError('oops')", ctx)


def test_execute_error_with_trailing_code(ctx):
    with pytest.raises(IPythonError):
        execute("raise ValueError('oops')\nprint('after error')", ctx)


def test_execute_multiline(ctx):
    result = execute("x = 5\ny = 3\nx + y", ctx)
    assert result == "8"


def test_execute_multiple_outputs(ctx):
    result = execute(
        "from IPython.display import display\ndisplay('hello')\ndisplay('world')", ctx
    )

    assert result == "'world'"  # only the most recent (text/plain repr)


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


# --- matplotlib ---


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

    result = execute(ipy_code, ctx)

    assert isinstance(result, ImageContent), "no image returned from ipython"

    ipy_png = base64.b64decode(result.data)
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
    from IPython.core.pylabtools import print_figure
    import matplotlib.pyplot as plt

    plt.switch_backend("agg")
    direct_png: bytes = print_figure(make_plot(), "png") # type: ignore

    fn_source = textwrap.dedent(inspect.getsource(make_plot))
    ipy_code = fn_source + "\nmake_plot()\n"

    result = execute(ipy_code, ctx)

    assert isinstance(result, ImageContent), "no image returned from ipython"

    ipy_png = base64.b64decode(result.data)
    assert len(ipy_png) > 0
    assert len(direct_png) == len(ipy_png)
    assert direct_png == ipy_png
