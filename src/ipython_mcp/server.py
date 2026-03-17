import base64
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pprint import pformat

from jupyter_client.blocking.client import BlockingKernelClient
from jupyter_client.manager import KernelManager

logging.basicConfig(level=logging.DEBUG)

from mcp.server.fastmcp import Context, FastMCP, Image
from mcp.server.session import ServerSession


@dataclass
class AppContext:
    manager: KernelManager
    client: BlockingKernelClient


@asynccontextmanager
async def app_lifespan(server: FastMCP) -> AsyncIterator[AppContext]:
    manager: KernelManager = KernelManager()
    manager.start_kernel()
    logging.info("Launched kernel")

    client = manager.client()
    client.start_channels()
    client.wait_for_ready()
    logging.info("Created kernel client")

    try:
        yield AppContext(manager=manager, client=client)
    finally:
        client.stop_channels()
        manager.shutdown_kernel()


mcp = FastMCP("IPython MCP", lifespan=app_lifespan)


def _extract_data(content: dict) -> str | Image | None:
    """Extract the relevant data from the ``content`` field on the jupyter response.

    Currently handles png images and plain text."""
    data = content.get("data", {})

    if "image/png" in data:
        return Image(data=base64.b64decode(data["image/png"]), format="png")

    return data.get("text/plain")


@mcp.tool()
def execute(code: str, ctx: Context[ServerSession, AppContext]) -> list[str | Image]:
    """Execute Python code in a persistent IPython kernel and return the output."""
    client = ctx.request_context.lifespan_context.client
    client.execute(code)

    outputs: list[str | Image] = []
    while True:
        msg = client.get_iopub_msg()

        content = msg["content"]
        msg_type = msg["msg_type"]

        logging.debug(f"Received message:\n{pformat(content)}")

        output = {
            "stream": content.get("text"),
            "execute_result": _extract_data(content),
            "display_data": _extract_data(content),
            "error": "\n".join(content["traceback"]) if msg_type == "error" else None,
        }.get(msg_type)

        if output is not None:
            outputs.append(output)

        if msg_type == "status" and content["execution_state"] == "idle":
            break

    return outputs


def main() -> None:
    mcp.run()
