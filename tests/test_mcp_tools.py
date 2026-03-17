# CLAUDE: write tests to test the functions decorated with @mcp.tool in server.py.
# use the app_lifespan context manager to create a pytest fixture that can inject the context object into the tests.
# aside from this, treat the tools as normal functions to be tested -- don't worry about the fact that they're mcp tools.
