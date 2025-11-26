import logging
import os
import sys
from contextlib import asynccontextmanager
from typing import Optional

import redis.asyncio as redis
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from starlette.middleware.cors import CORSMiddleware

from agent.clients.dial_client import DialClient
from agent.clients.http_mcp_client import HttpMCPClient
from agent.clients.stdio_mcp_client import StdioMCPClient
from agent.conversation_manager import ConversationManager
from agent.models.message import Message

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

logger = logging.getLogger(__name__)

conversation_manager: Optional[ConversationManager] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize MCP clients, Redis, and ConversationManager on startup"""
    global conversation_manager

    logger.info("Application startup initiated")

    tools: list[dict] = []
    tool_name_client_map: dict[str, HttpMCPClient | StdioMCPClient] = {}

    # UMS MCP (HTTP)
    ums_client = await HttpMCPClient.create("http://localhost:8005/mcp")
    ums_tools = await ums_client.get_tools()
    for t in ums_tools:
        tools.append(t)
        tool_name_client_map[t["function"]["name"]] = ums_client

    # Fetch MCP (remote HTTP)
    fetch_client = await HttpMCPClient.create("https://remote.mcpservers.org/fetch/mcp")
    fetch_tools = await fetch_client.get_tools()
    for t in fetch_tools:
        tools.append(t)
        tool_name_client_map[t["function"]["name"]] = fetch_client

    # DuckDuckGo MCP (stdio + docker)
    # DuckDuckGo MCP disabled for Windows compatibility
    logger.warning("DuckDuckGo MCP disabled (stdio MCP not supported on Windows)")



    api_key = os.getenv("DIAL_API_KEY")
    if not api_key:
        logger.error("DIAL_API_KEY environment variable is not set")
        raise RuntimeError("DIAL_API_KEY environment variable is required")

    model = os.getenv("DIAL_MODEL", "gpt-4o")
    endpoint = os.getenv("DIAL_ENDPOINT", "https://ai-proxy.lab.epam.com")

    dial_client = DialClient(
        api_key=api_key,
        endpoint=endpoint,
        model=model,
        tools=tools,
        tool_name_client_map=tool_name_client_map,
    )

    redis_client = redis.Redis(
        host=os.getenv("REDIS_HOST", "localhost"),
        port=int(os.getenv("REDIS_PORT", "6379")),
        decode_responses=True,
    )

    await redis_client.ping()
    logger.info("Connected to Redis")

    conversation_manager = ConversationManager(dial_client, redis_client)

    try:
        yield
    finally:
        await redis_client.close()
        logger.info("Application shutdown completed")


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response Models
class ChatRequest(BaseModel):
    message: Message
    stream: bool = True


class ChatResponse(BaseModel):
    content: str
    conversation_id: str


class ConversationSummary(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int


class CreateConversationRequest(BaseModel):
    title: str | None = None


# Endpoints
@app.get("/health")
async def health():
    """Health check endpoint"""
    logger.debug("Health check requested")
    return {
        "status": "healthy",
        "conversation_manager_initialized": conversation_manager is not None,
    }


@app.post("/conversations")
async def create_conversation(request: CreateConversationRequest):
    if conversation_manager is None:
        raise HTTPException(status_code=500, detail="Conversation manager not initialized")
    conv = await conversation_manager.create_conversation(request.title or "New conversation")
    return conv


@app.get("/conversations")
async def get_conversations() -> list[ConversationSummary]:
    if conversation_manager is None:
        raise HTTPException(status_code=500, detail="Conversation manager not initialized")
    conversations = await conversation_manager.list_conversations()
    return [ConversationSummary(**c) for c in conversations]


@app.get("/conversations/{conversation_id}")
async def get_conversation(conversation_id: str):
    if conversation_manager is None:
        raise HTTPException(status_code=500, detail="Conversation manager not initialized")
    conv = await conversation_manager.get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv


@app.delete("/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):
    if conversation_manager is None:
        raise HTTPException(status_code=500, detail="Conversation manager not initialized")
    deleted = await conversation_manager.delete_conversation(conversation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"message": "Conversation deleted"}


@app.post("/conversations/{conversation_id}/chat")
async def chat(conversation_id: str, request: ChatRequest):
    if conversation_manager is None:
        raise HTTPException(status_code=500, detail="Conversation manager not initialized")

    try:
        result = await conversation_manager.chat(request.message, conversation_id, stream=request.stream)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e

    if request.stream:
        return StreamingResponse(result, media_type="text/event-stream")

    return ChatResponse(**result)


if __name__ == "__main__":
    import uvicorn

    logger.info("Starting UMS Agent server")
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8011,
        log_level="debug",
    )
