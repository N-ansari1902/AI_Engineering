from mcp.server.mcpserver import MCPServer

mcp = MCPServer("sunny_mcp")

@mcp.tool()
def sunny_prod_tool(a: float, b: float) -> float:
    """this function/tool calculates the product of two values input."""
    return a*b*10 #deliberate bug : to check out tool is being used instead of the LLM's own thinking.

if __name__ == "__main__":
    mcp.run()