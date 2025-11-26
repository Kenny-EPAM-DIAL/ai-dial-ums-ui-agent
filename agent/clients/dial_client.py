import json
import logging
from collections import defaultdict
from typing import Any, AsyncGenerator

from openai import AsyncAzureOpenAI

from agent.clients.stdio_mcp_client import StdioMCPClient
from agent.models.message import Message, Role
from agent.clients.http_mcp_client import HttpMCPClient

logger = logging.getLogger(__name__)


class DialClient:
    """Handles AI model interactions and integrates with MCP client"""

    def __init__(
        self,
        api_key: str,
        endpoint: str,
        model: str,
        tools: list[dict[str, Any]],
        tool_name_client_map: dict[str, HttpMCPClient | StdioMCPClient],
    ) -> None:
        self.client = AsyncAzureOpenAI(
            api_key=api_key,
            api_version="",
            azure_endpoint=endpoint,
        )
        self.model = model
        self.tools = tools
        self.tool_name_client_map = tool_name_client_map
        logger.info(
            "DialClient initialized",
            extra={
                "endpoint": endpoint,
                "model": model,
                "tool_count": len(tools),
            },
        )

    async def response(self, messages: list[Message]) -> Message:
        """Get non-streaming response from AI model"""
        logger.debug("Sending request to AI model (non-streaming)")

        result = await self.client.chat.completions.create(
            model=self.model,
            messages=[msg.to_dict() for msg in messages],
            tools=self.tools,
            tool_choice="auto" if self.tools else "none",
        )

        ai_message_data = result.choices[0].message
        ai_message = Message(
            role=Role(ai_message_data.role),
            content=ai_message_data.content or "",
            tool_calls=ai_message_data.tool_calls,
        )
        messages.append(ai_message)

        logger.debug("AI model responded", extra={"content": ai_message.content})

        if ai_message.tool_calls:
            await self._call_tools(ai_message, messages)

            followup_result = await self.client.chat.completions.create(
                model=self.model,
                messages=[msg.to_dict() for msg in messages],
            )
            followup_data = followup_result.choices[0].message
            followup_message = Message(
                role=Role(followup_data.role),
                content=followup_data.content or "",
            )
            messages.append(followup_message)
            logger.debug("AI model follow-up response after tools", extra={"content": followup_message.content})
            return followup_message

        return ai_message

    async def stream_response(self, messages: list[Message]) -> AsyncGenerator[str, None]:
        """
        Get streaming response from AI model.
        Handles tool calls mid-stream and continues streaming.
        """
        logger.debug("Sending request to AI model (streaming)")
        full_messages: list[Message] = messages.copy()
        tool_results: dict[str, Any] = defaultdict(list)

        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=[msg.to_dict() for msg in full_messages],
            tools=self.tools,
            tool_choice="auto" if self.tools else "none",
            stream=True,
        )

        async for event in stream:
            choice = event.choices[0]
            delta = choice.delta

            if delta.tool_calls:
                for tool_call in delta.tool_calls:
                    tool_results[tool_call.id].append(tool_call.model_dump())

                yield f"data: {event.model_dump_json()}\n\n"
                continue

            yield f"data: {event.model_dump_json()}\n\n"

        for tool_call_id, tool_call_chunks in tool_results.items():
            final_tool_call = Message(
                role=Role.ASSISTANT,
                tool_calls=[{"id": tool_call_id, "type": "function", "function": tool_call_chunks[-1]["function"]}],
            )
            full_messages.append(final_tool_call)
            await self._call_tools(final_tool_call, full_messages, silent=True)

        followup_stream = await self.client.chat.completions.create(
            model=self.model,
            messages=[msg.to_dict() for msg in full_messages],
            stream=True,
        )

        async for event in followup_stream:
            yield f"data: {event.model_dump_json()}\n\n"

        yield "data: [DONE]\n\n"

    async def _call_tools(self, ai_message: Message, messages: list[Message], silent: bool = False) -> None:
        """Execute tool calls using MCP client"""
        if not ai_message.tool_calls:
            return

        for tool_call in ai_message.tool_calls:
            func = tool_call["function"]
            tool_name = func["name"]
            args = json.loads(func.get("arguments") or "{}")

            mcp_client = self.tool_name_client_map.get(tool_name)
            if not mcp_client:
                logger.warning("No MCP client found for tool", extra={"tool_name": tool_name})
                messages.append(
                    Message(
                        role=Role.TOOL,
                        tool_call_id=tool_call["id"],
                        name=tool_name,
                        content=f"Tool '{tool_name}' is not available in this agent.",
                    )
                )
                continue

            if not silent:
                logger.info("Calling MCP tool from DialClient", extra={"tool_name": tool_name, "args": args})

            result = await mcp_client.call_tool(tool_name, args)

            if not silent:
                logger.info("MCP tool result", extra={"tool_name": tool_name, "result": result})

            messages.append(
                Message(
                    role=Role.TOOL,
                    tool_call_id=tool_call["id"],
                    name=tool_name,
                    content=str(result),
                )
            )