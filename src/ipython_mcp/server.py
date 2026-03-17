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


def _parse_message(msg_type: str, content: dict) -> ContentBlock | None:
    """Convert a Jupyter iopub message into an MCP content block, or None to skip it."""
    if msg_type == "stream":
        return TextContent(type="text", text=content.get("text", ""))

    if msg_type in ("execute_result", "display_data"):
        data = content.get("data", {})

        for mimetype in ("image/png", "image/jpeg"):
            if mimetype in data:
                return ImageContent(
                    type="image",
                    data=data[mimetype],
                    mimeType=mimetype,
                )

        if text := data.get("text/plain"):
            return TextContent(type="text", text=text)

    if msg_type == "error":
        return TextContent(type="text", text="\n".join(content["traceback"]))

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

        if output := _parse_message(msg_type, msg_content):
            content.append(output)

        if msg_type == "status" and msg_content["execution_state"] == "idle":
            break

    return CallToolResult(content=content)


def main() -> None:
    mcp.run()
