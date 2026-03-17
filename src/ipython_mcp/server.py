import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pprint import pformat

from jupyter_client.blocking.client import BlockingKernelClient
from jupyter_client.manager import KernelManager
from mcp.server.fastmcp import Context, FastMCP
from mcp.server.session import ServerSession
from mcp.types import CallToolResult, ContentBlock, ImageContent, TextContent

logging.basicConfig(level=logging.DEBUG)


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


def _extract_data(content: dict) -> TextContent | ImageContent | None:
    """Extract the relevant data from the ``content`` field on the jupyter response.

    Currently handles png images and plain text."""
    data = content.get("data", {})

    for mimetype in "image/png", "image/jpeg":
        if mimetype in data:
            return ImageContent(type="image", data=data[mimetype], mimeType=mimetype)

    if text := data.get("text/plain"):
        return TextContent(type="text", text=text)

    return None


@mcp.tool()
def execute(code: str, ctx: Context[ServerSession, AppContext]) -> CallToolResult:
    """Execute Python code in a persistent IPython kernel and return the output."""
    client = ctx.request_context.lifespan_context.client
    client.execute(code)

    content: list[ContentBlock] = []
    while True:
        msg = client.get_iopub_msg()

        msg_content = msg["content"]
        msg_type = msg["msg_type"]

        logging.debug(f"Received message:\n{pformat(msg_content)}")

        output = {
            "stream": TextContent(type="text", text=msg_content.get("text", "")),
            "execute_result": _extract_data(msg_content),
            "display_data": _extract_data(msg_content),
            "error": TextContent(type="text", text="\n".join(msg_content["traceback"]))
            if msg_type == "error"
            else None,
        }.get(msg_type)

        if output is not None:
            content.append(output)

        if msg_type == "status" and msg_content["execution_state"] == "idle":
            break

    return CallToolResult(content=content)


def main() -> None:
    mcp.run()
