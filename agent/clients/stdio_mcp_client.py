import logging
from typing import Optional, Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.types import CallToolResult, TextContent

logger = logging.getLogger(__name__)


class StdioMCPClient:
    """Handles MCP server connection and tool execution via stdio + Docker."""

    def __init__(self, docker_image: str) -> None:
        self.docker_image = docker_image
        self.session: Optional[ClientSession] = None
        self._stdio_context = None
        self._session_context = None
        logger.debug(
            "StdioMCPClient instance created",
            extra={"docker_image": docker_image},
        )

    @classmethod
    async def create(cls, docker_image: str) -> "StdioMCPClient":
        """Async factory constructor that connects to the MCP server."""
        logger.info("Creating StdioMCPClient", extra={"docker_image": docker_image})
        instance = cls(docker_image)
        await instance.connect()
        return instance

    async def connect(self) -> None:
        """Start Docker container and establish stdio MCP session."""
        logger.info(
            "Connecting to MCP server via stdio",
            extra={"docker_image": self.docker_image},
        )

        params = StdioServerParameters(command="docker", args=["run", "-i", self.docker_image])
        self._stdio_context = stdio_client(params)
        read_stream, write_stream = await self._stdio_context.__aenter__()

        self._session_context = ClientSession(read_stream, write_stream)
        self.session = await self._session_context.__aenter__()

        init_result = await self.session.initialize()
        logger.info(
            "Stdio MCP session initialized",
            extra={
                "docker_image": self.docker_image,
                "init_result": init_result.model_dump(),
            },
        )

    async def get_tools(self) -> list[dict[str, Any]]:
        """Retrieve tools from the stdio MCP server and adapt them to DIAL/OpenAI schema."""
        if not self.session:
            logger.error("Attempted to get tools without active session")
            raise RuntimeError("MCP client not connected. Call connect() first.")

        logger.debug(
            "Fetching tools from stdio MCP server",
            extra={"docker_image": self.docker_image},
        )
        tools = await self.session.list_tools()

        tool_list: list[dict[str, Any]] = []
        for tool in tools.tools:
            input_schema = tool.inputSchema
            if hasattr(input_schema, "model_dump"):
                parameters = input_schema.model_dump()
            else:
                parameters = dict(input_schema) if isinstance(input_schema, dict) else {}

            tool_dict: dict[str, Any] = {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": parameters,
                },
            }
            tool_list.append(tool_dict)

        logger.info(
            "Retrieved tools from stdio MCP server",
            extra={
                "docker_image": self.docker_image,
                "tool_count": len(tool_list),
                "tool_names": [t["function"]["name"] for t in tool_list],
            },
        )
        return tool_list

    async def call_tool(self, tool_name: str, tool_args: dict[str, Any]) -> Any:
        """Call a specific tool and normalize the result."""
        if not self.session:
            logger.error(
                "Attempted to call tool without active session",
                extra={"tool_name": tool_name},
            )
            raise RuntimeError("MCP client not connected. Call connect() first.")

        logger.info(
            "Calling stdio MCP tool",
            extra={
                "docker_image": self.docker_image,
                "tool_name": tool_name,
                "tool_args": tool_args,
            },
        )

        tool_result: CallToolResult = await self.session.call_tool(tool_name, tool_args)
        content = tool_result.content

        logger.debug(
            "Stdio MCP tool result received",
            extra={"tool_name": tool_name, "content": content},
        )

        if len(content) == 1 and isinstance(content[0], TextContent):
            return content[0].text

        return content
