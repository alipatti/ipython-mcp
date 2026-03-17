import logging
from pprint import pformat

from jupyter_client.blocking.client import BlockingKernelClient
from jupyter_client.manager import KernelManager

logging.basicConfig(level=logging.DEBUG)


def execute(code: str, *, client: BlockingKernelClient) -> list[dict]:
    client.execute(code)

    messages = []
    while True:
        msg = client.get_iopub_msg()

        messages.append(msg["content"])

        logging.debug(
            f"Recieved message:\n{pformat(msg['content'])}",
        )

        if msg["msg_type"] == "status" and msg["content"]["execution_state"] == "idle":
            break

    return messages


def test():
    manager, client = start_kernel()
    execute(
        "import time\nprint('hello', end='')\ntime.sleep(1)\nprint('world')",
        client=client,
    )

    execute(
        "import time\nprint('hello', end='')\ntime.sleep(1)\nprint('world')",
        client=client,
    )

    client.stop_channels()
    manager.shutdown_kernel()


def start_kernel() -> tuple[KernelManager, BlockingKernelClient]:
    # start a jupyter kernel
    manager: KernelManager = KernelManager()
    manager.start_kernel()

    logging.info("Launched kernel")

    # create a client
    client = manager.client()
    client.start_channels()
    client.wait_for_ready()

    logging.info("Created kernel client")

    return manager, client
