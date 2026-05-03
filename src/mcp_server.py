"""MCP server exposing GitHub PR tools and the review orchestrator.

Run with: python -m src.mcp_server
Add to Claude Desktop's config to use it as a connector.
"""
import asyncio
import json
import logging

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

from src.tools.github_tools import (
    parse_pr_url,
    fetch_pr_metadata,
    fetch_pr_diff,
    fetch_pr_files,
)
from src.orchestrator import Orchestrator
from src.models import ReviewRequest

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("mcp-code-reviewer")

server = Server("code-reviewer")
orchestrator = Orchestrator()


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="fetch_pr_metadata",
            description="Get title, description, author, and stats for a GitHub PR.",
            inputSchema={
                "type": "object",
                "properties": {
                    "pr_url": {"type": "string", "description": "Full GitHub PR URL"},
                },
                "required": ["pr_url"],
            },
        ),
        Tool(
            name="fetch_pr_diff",
            description="Fetch the unified diff of a GitHub PR.",
            inputSchema={
                "type": "object",
                "properties": {
                    "pr_url": {"type": "string", "description": "Full GitHub PR URL"},
                },
                "required": ["pr_url"],
            },
        ),
        Tool(
            name="list_pr_files",
            description="List all files changed in a PR with patches.",
            inputSchema={
                "type": "object",
                "properties": {
                    "pr_url": {"type": "string", "description": "Full GitHub PR URL"},
                },
                "required": ["pr_url"],
            },
        ),
        Tool(
            name="review_pr",
            description=(
                "Run a full multi-agent review (security + performance + style + critic) "
                "on a GitHub PR or raw diff. Returns structured findings."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "pr_url": {"type": "string", "description": "GitHub PR URL"},
                    "diff": {"type": "string", "description": "Raw unified diff (alternative to pr_url)"},
                },
            },
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    try:
        if name == "fetch_pr_metadata":
            owner, repo, num = parse_pr_url(arguments["pr_url"])
            data = await fetch_pr_metadata(owner, repo, num)
            slim = {
                "title": data.get("title"),
                "body": data.get("body"),
                "user": data.get("user", {}).get("login"),
                "state": data.get("state"),
                "additions": data.get("additions"),
                "deletions": data.get("deletions"),
                "changed_files": data.get("changed_files"),
            }
            return [TextContent(type="text", text=json.dumps(slim, indent=2))]

        if name == "fetch_pr_diff":
            owner, repo, num = parse_pr_url(arguments["pr_url"])
            diff = await fetch_pr_diff(owner, repo, num)
            return [TextContent(type="text", text=diff)]

        if name == "list_pr_files":
            owner, repo, num = parse_pr_url(arguments["pr_url"])
            files = await fetch_pr_files(owner, repo, num)
            slim = [
                {
                    "filename": f["filename"],
                    "status": f["status"],
                    "additions": f["additions"],
                    "deletions": f["deletions"],
                }
                for f in files
            ]
            return [TextContent(type="text", text=json.dumps(slim, indent=2))]

        if name == "review_pr":
            request = ReviewRequest(
                pr_url=arguments.get("pr_url"),
                diff=arguments.get("diff"),
            )
            review = await orchestrator.review(request)
            return [TextContent(type="text", text=review.model_dump_json(indent=2))]

        return [TextContent(type="text", text=f"Unknown tool: {name}")]

    except Exception as e:
        logger.exception(f"Tool {name} failed")
        return [TextContent(type="text", text=f"Error: {e}")]


async def main():
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
