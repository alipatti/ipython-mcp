from __future__ import annotations

import ast
import logging
import os
import shutil
import subprocess
import tempfile
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from pprint import pformat
from typing import Literal

from jupyter_client.blocking.client import BlockingKernelClient
from jupyter_client.kernelspec import KernelSpec
from jupyter_client.manager import KernelManager
from mcp.server.fastmcp import Context, FastMCP
from mcp.types import ImageContent

# logging.basicConfig(level=logging.DEBUG)


@dataclass
class AppContext:
    manager: KernelManager
    client: BlockingKernelClient


class IPythonError(Exception):
    def __init__(
        self,
        name: str,
        value: str,
        traceback: list[str],
        preceding_output: str = "",
    ) -> None:
        message = f"{name}: {value}\n\n{'\n'.join(traceback)}"

        if preceding_output:
            message = f"output before error:\n{preceding_output}\n\n{message}"

        super().__init__(message)

    @classmethod
    def from_content(cls, content: dict, preceding_output: str = "") -> IPythonError:
        return cls(
            content["ename"],
            content["evalue"],
            content["traceback"],
            preceding_output,
        )


type IPythonOutput = str | ImageContent


@asynccontextmanager
async def app_lifespan(server: FastMCP) -> AsyncGenerator[AppContext]:
    python = _find_python()
    logging.info(f"Using Python: {python}")

    spec = KernelSpec(
        argv=[python, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        display_name="ipython-mcp",
        language="python",
    )

    with tempfile.TemporaryDirectory() as ipython_dir:
        manager: KernelManager = KernelManager()
        manager._kernel_spec = spec

        manager.start_kernel(env={**os.environ, "IPYTHONDIR": ipython_dir})
        logging.info("Launched kernel")

        client = manager.client()
        client.start_channels()
        client.wait_for_ready()
        logging.info("Created kernel client")

        startup_script = (Path(__file__).parent / "ipython_startup.py").read_text()
        if _execute(startup_script, client):
            raise RuntimeError("startup script had unexpected output")
        logging.info("Configured ipython session")

        try:
            yield AppContext(manager=manager, client=client)

        finally:
            client.stop_channels()
            manager.shutdown_kernel()


server = FastMCP(
    "IPython MCP",
    lifespan=app_lifespan,
    instructions=(
        "A persistent IPython kernel for executing Python code. "
        "State (variables, imports, definitions) is shared across all tool calls. "
        "Use `execute` to run code and capture output, `list_variables` to inspect "
        "the current namespace, `inspect_object` to look up documentation, and "
        "`reset` to clear the namespace between unrelated tasks."
    ),
)


@server.tool(structured_output=False)
def execute(code: str, ctx: Context) -> list[IPythonOutput]:
    """Execute Python code in a persistent IPython kernel and return the output.

    State is preserved between calls: variables, imports, and definitions from
    prior executions remain available. IPython cell magics (e.g. %%time, %%bash)
    are supported.

    Every output the cell produces is returned, in order: anything printed to
    stdout or stderr, anything displayed, and the value of the final statement.
    Text output is returned as a string, graphical output as an image. If the
    cell raises, execution stops there and the traceback is returned as an error.

    Plots and images are returned inline in the tool result and are visible
    to the user as soon as `execute` returns. Do not save figures unless explicitly asked -- simply make the figure the final statement of the cell and it will be returned and displayed to both you (the agent) and the user.

    To show more than one figure from a single cell, call `display(fig)` on each
    figure as you build it. Each displayed figure is returned in order, interleaved
    with any surrounding text output, so a single cell can produce a whole series of
    plots. Only the final statement is shown automatically; every other figure needs
    an explicit `display()` call.
    """
    client = ctx.request_context.lifespan_context.client
    return _execute(code, client)


@server.tool()
def list_variables(ctx: Context) -> list[str]:
    """List all variable names currently defined in the IPython kernel namespace.

    Returns a sorted list of variable names. Useful for inspecting kernel state
    before deciding what to execute or inspect next.
    """
    client = ctx.request_context.lifespan_context.client

    result = _execute("%who_ls", client)[-1]
    assert isinstance(result, str)

    return ast.literal_eval(result)


@server.tool()
def inspect_object(
    object_name: str,
    ctx: Context,
    include_source_code: bool = False,
) -> str:
    """Get the docstring, type, signature, and metadata of an object in the kernel namespace.

    The object must already be defined in the kernel (via a prior ``execute`` call).
    Set ``include_source_code=True`` to also retrieve the full source code when
    available (equivalent to IPython's ``??obj`` syntax).
    """
    client = ctx.request_context.lifespan_context.client

    magic = "%pinfo2" if include_source_code else "%pinfo"

    result = _execute(f"{magic} {object_name}", client)[-1]
    assert isinstance(result, str)

    return result


@server.tool()
def reset(ctx: Context) -> Literal[True]:
    """Clear all variables and free memory in the IPython kernel namespace.

    Equivalent to running ``%reset -f`` followed by garbage collection. Use this
    to start fresh between unrelated tasks or when memory usage is a concern.
    """
    execute("%reset -f\nimport gc\ngc.collect()", ctx)
    return True


def _execute(code: str, client: BlockingKernelClient) -> list[IPythonOutput]:
    client.execute(code)

    outputs: list[IPythonOutput] = []
    error: dict | None = None

    while True:
        msg = client.get_iopub_msg()

        msg_content = msg["content"]
        msg_type = msg["msg_type"]

        logging.debug(f"Received message:\n{pformat(msg_content)}")

        # once the cell has errored, drain the channel without collecting more
        # output so the next execution starts from a clean iopub queue
        if error is None:
            if msg_type == "error":
                error = msg_content

            elif (output := _parse_message(msg_type, msg_content)) is not None:
                outputs.append(output)

        if msg_type == "status" and msg_content["execution_state"] == "idle":
            break

    if error is not None:
        text = "\n".join(o for o in outputs if isinstance(o, str))
        raise IPythonError.from_content(error, text)

    return outputs


def _parse_message(msg_type: str, content: dict) -> IPythonOutput | None:
    """Convert a Jupyter iopub message into a structured output, or None to skip it."""
    if msg_type == "stream":
        text = content["text"]
        return f"stderr:\n{text}" if content["name"] == "stderr" else text

    if msg_type in ("execute_result", "display_data"):
        data = content.get("data", {})

        for mime_type in ("image/png", "image/jpeg"):
            if mime_type in data:
                return ImageContent(
                    type="image",
                    data=data[mime_type],
                    mimeType=mime_type,
                )

        return data.get("text/plain")

    return None


def _git_root() -> Path | None:
    cmd = ["git", "rev-parse", "--show-toplevel"]

    try:
        return Path(subprocess.check_output(cmd, text=True).strip())

    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _find_python() -> str | None:

    path = os.environ.get("PATH") or ""

    if venv := os.environ.get("VIRTUAL_ENV"):
        path = str(Path(venv) / "bin") + os.pathsep + path

    elif root := _git_root():
        path = str(root / ".venv" / "bin") + os.pathsep + path

    python = shutil.which("python3", path=path)

    logging.info(f"Using {python}")

    if not python:
        raise OSError("no python3 found in current environment")

    return python
