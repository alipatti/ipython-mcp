from __future__ import annotations

import ast
import logging
import os
import subprocess
import shutil
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from pprint import pformat
from typing import Literal, Self

from jupyter_client.blocking.client import BlockingKernelClient
from jupyter_client.kernelspec import KernelSpec
from jupyter_client.manager import KernelManager
from mcp.server.fastmcp import Context, FastMCP
from mcp.server.session import ServerSession
from mcp.types import ImageContent

# logging.basicConfig(level=logging.DEBUG)


@dataclass
class AppContext:
    manager: KernelManager
    client: BlockingKernelClient


# CLAUDE: make it so this works properly
class IPythonError(Exception):
    name: str
    value: str
    traceback: str

    @classmethod
    def from_content(cls, content: dict) -> IPythonError:
        error = IPythonError()

        error.name = content["ename"]
        error.value = content["evalue"]
        error.traceback = content["traceback"]

        return error


type IPythonOutput = str | ImageContent | None


@asynccontextmanager
async def app_lifespan(server: FastMCP) -> AsyncIterator[AppContext]:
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


mcp = FastMCP("IPython MCP", lifespan=app_lifespan)


@mcp.tool()
def execute(code: str, ctx: Context[ServerSession, AppContext]) -> IPythonOutput:
    """Execute Python code in a persistent IPython kernel and return the output.

    IPython cell magics are supported, e.g. %timeit.
    See %quickref for a quickstart sheet."""
    client = ctx.request_context.lifespan_context.client
    return _execute(code, client)


@mcp.tool()
def list_variables(ctx: Context[ServerSession, AppContext]) -> list[str]:
    """List all variables in the current kernel namespace."""
    client = ctx.request_context.lifespan_context.client

    result = _execute("%who_ls", client)
    assert isinstance(result, str)

    return ast.literal_eval(result)


@mcp.tool()
def inspect_object(
    object_name: str,
    ctx: Context[ServerSession, AppContext],
    include_source_code: bool = False,
) -> str:
    """Get the docstring, signature, and metadata of an object in the namespace.

    Set ``include_source_code=True`` to also retrieve the full source code, if available
    (equivalent to ``??obj``)."""
    client = ctx.request_context.lifespan_context.client

    magic = "%pinfo2" if include_source_code else "%pinfo"
    result = _execute(f"{magic} {object_name}", client)
    assert isinstance(result, str)

    return result


@mcp.tool()
def reset(ctx: Context[ServerSession, AppContext]) -> Literal[True]:
    """Reset the kernel namespace using the %reset magic."""
    execute("%reset -f\nimport gc\ngc.collect()", ctx)
    return True


def _execute(code: str, client: BlockingKernelClient) -> IPythonOutput:
    client.execute(code)

    content = None

    while True:
        msg = client.get_iopub_msg()

        msg_content = msg["content"]
        msg_type = msg["msg_type"]

        logging.debug(f"Received message:\n{pformat(msg_content)}")

        if output := _parse_message(msg_type, msg_content):
            content = output

        if msg_type == "status" and msg_content["execution_state"] == "idle":
            break

    if isinstance(content, IPythonError):
        raise content

    return content


def _parse_message(msg_type: str, content: dict) -> IPythonOutput | None:
    """Convert a Jupyter iopub message into a structured output, or None to skip it."""
    if msg_type == "stream":
        return content.get("text")

    if msg_type in ("execute_result", "display_data"):
        data = content.get("data", {})

        for mime_type in ("image/png", "image/jpeg"):
            if mime_type in data:
                return ImageContent(
                    type="image",
                    data=data[mime_type],
                    mimeType=mime_type,
                )

        if text := data.get("text/plain"):
            return text

    if msg_type == "error":
        return IPythonError.from_content(content)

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
        raise EnvironmentError("no python3 found in current environment")

    return python
