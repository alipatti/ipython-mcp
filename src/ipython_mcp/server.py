from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from jupyter_client.blocking.client import BlockingKernelClient
from jupyter_client.manager import KernelManager
from mcp.server.fastmcp import Context, FastMCP
from mcp.server.session import ServerSession


@dataclass
class AppContext:
    manager: KernelManager
    client: BlockingKernelClient


@asynccontextmanager
async def app_lifespan(server: FastMCP) -> AsyncIterator[AppContext]:
    manager: KernelManager = KernelManager()
    manager.start_kernel()

    client = manager.client()
    client.start_channels()
    client.wait_for_ready()

    try:
        yield AppContext(manager=manager, client=client)
    finally:
        client.stop_channels()
        manager.shutdown_kernel()


mcp = FastMCP("IPython MCP", lifespan=app_lifespan)


@mcp.tool()
def execute(code: str, ctx: Context[ServerSession, AppContext]) -> str:
    """Execute Python code in a persistent IPython kernel and return the output."""
    client = ctx.request_context.lifespan_context.client
    client.execute(code)

    outputs = []
    while True:
        msg = client.get_iopub_msg()

        content = msg["content"]
        msg_type = msg["msg_type"]

        output = {
            "stream": content.get("text"),
            "execute_result": content.get("data", {}).get("text/plain"),
            "error": "\n".join(content["traceback"]) if msg_type == "error" else None,
        }.get(msg_type)

        if output is not None:
            outputs.append(output)

        if msg_type == "status" and content["execution_state"] == "idle":
            break

    return "".join(outputs)


def main() -> None:
    mcp.run()
