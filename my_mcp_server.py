from mcp.server.fastmcp import FastMCP

# Initialize FastMCP server
mcp = FastMCP("Grocery")


@mcp.tool()
def get_price(item: str) -> str:
    """Return today's price for a grocery item."""
    prices = {
        "apple": "30 rupees",
        "banana": "10 rupees",
        "milk": "50 rupees",
    }
    return prices.get(item.lower(), "Not available")


if __name__ == "__main__":
    mcp.run()