import cyclopts

app = cyclopts.App(name="repl-mcp")


@app.command
def ipython() -> None:
    """Run the IPython MCP server."""
    from repl_mcp import ipython_mcp

    ipython_mcp.run()


if __name__ == "__main__":
    app()
