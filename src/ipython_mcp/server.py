import ast
import logging
import os
import subprocess
import shutil
import tempfile
import textwrap
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from pprint import pformat
from typing import Literal

from jupyter_client.blocking.client import BlockingKernelClient
from jupyter_client.kernelspec import KernelSpec
from jupyter_client.manager import KernelManager
from mcp.server.fastmcp import Context, FastMCP
from mcp.server.session import ServerSession
from pydantic import BaseModel

logging.basicConfig(level=logging.DEBUG)


@dataclass
class AppContext:
    manager: KernelManager
    client: BlockingKernelClient


class TextOutput(BaseModel):
    text: str


class ImageOutput(BaseModel):
    data: str
    mime_type: str


class ErrorOutput(BaseModel):
    name: str
    value: str
    traceback: str


type IPythonOutput = TextOutput | ImageOutput | ErrorOutput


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

        _execute(
            "import IPython.core.page\nIPython.core.page.page = lambda data, start=0, screen_lines=0, pager_cmd=None: print(data)",
            client,
        )
        logging.info("Disabled pagination")

        _execute("%colors NoColor", client)
        logging.info("Disabled coloring and syntax highlighting")

        _execute("%load_ext autoreload\n%autoreload 2", client)
        logging.info("Enabled autoreload")

        _execute(
            textwrap.dedent("""
                %matplotlib inline
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib_inline.backend_inline as bi
                bi.set_matplotlib_formats("png")
            """),
            client,
        )
        logging.info("Set matplotlib to output inline pngs")

        try:
            yield AppContext(manager=manager, client=client)

        finally:
            client.stop_channels()
            manager.shutdown_kernel()


mcp = FastMCP("IPython MCP", lifespan=app_lifespan)


@mcp.tool()
def execute(code: str, ctx: Context[ServerSession, AppContext]) -> list[IPythonOutput]:
    """Execute Python code in a persistent IPython kernel and return the output.

    IPython cell magics are supported, e.g. %timeit.
    See %quickref for a quickstart sheet."""
    client = ctx.request_context.lifespan_context.client
    return _execute(code, client)


@mcp.tool()
def list_variables(ctx: Context[ServerSession, AppContext]) -> list[str]:
    """List all variables in the current kernel namespace."""
    client = ctx.request_context.lifespan_context.client
    result: TextOutput = _execute("%who_ls", client)[0]  # type: ignore
    return ast.literal_eval(result.text)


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
    result: TextOutput = _execute(f"{magic} {object_name}", client)[0]  # type: ignore

    return result.text


@mcp.tool()
def reset(ctx: Context[ServerSession, AppContext]) -> Literal[True]:
    """Reset the kernel namespace using the %reset magic."""
    execute("%reset -f\nimport gc\ngc.collect()", ctx)
    return True


def _execute(code: str, client: BlockingKernelClient) -> list[IPythonOutput]:
    client.execute(code)

    content: list[IPythonOutput] = []
    while True:
        msg = client.get_iopub_msg()

        msg_content = msg["content"]
        msg_type = msg["msg_type"]

        logging.debug(f"Received message:\n{pformat(msg_content)}")

        if output := _parse_message(msg_type, msg_content):
            content.append(output)

        if msg_type == "status" and msg_content["execution_state"] == "idle":
            break

    return content


def _parse_message(msg_type: str, content: dict) -> IPythonOutput | None:
    """Convert a Jupyter iopub message into a structured output, or None to skip it."""
    if msg_type == "stream":
        return TextOutput(text=content.get("text", ""))

    if msg_type in ("execute_result", "display_data"):
        data = content.get("data", {})

        for mime_type in ("image/png", "image/jpeg"):
            if mime_type in data:
                return ImageOutput(data=data[mime_type], mime_type=mime_type)

        if text := data.get("text/plain"):
            return TextOutput(text=text)

    if msg_type == "error":
        return ErrorOutput(
            name=content["ename"],
            value=content["evalue"],
            traceback="\n".join(content["traceback"]),
        )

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
