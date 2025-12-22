"""
AI Chat Router
FastAPI router for AI-powered chat endpoints
"""

import logging
from fastapi import APIRouter, HTTPException

from models.chat import ChatRequest, ChatResponse
from controllers.ai_chat_controller import (
    handle_ai_chat_message,
    clear_user_session,
    get_user_session,
    get_chat_analytics
)

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/ai-chat", response_model=ChatResponse)
async def ai_chat_endpoint(request: ChatRequest) -> ChatResponse:
    """
    AI-powered chat endpoint for intelligent job search conversations
    
    This endpoint uses advanced AI to understand user intent, extract entities,
    and provide contextual responses for job searching without any hardcoded patterns.
    
    Features:
    - Dynamic intent classification
    - Intelligent entity extraction (skills, location, experience)
    - Conversational state management
    - Agentic behavior with smart question generation
    - Context-aware job search
    
    Args:
        request: Chat request with user message and context
        
    Returns:
        Intelligent response with suggestions and job results
    """
    try:
        if not request.message or not request.message.strip():
            raise HTTPException(status_code=400, detail="Message cannot be empty")
        
        response = await handle_ai_chat_message(request)
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"AI chat endpoint error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.delete("/ai-chat/session/{user_id}")
async def clear_session_endpoint(user_id: str):
    """
    Clear a user's conversation session
    
    Args:
        user_id: The user's unique identifier
        
    Returns:
        Success confirmation
    """
    try:
        if not user_id or not user_id.strip():
            raise HTTPException(status_code=400, detail="User ID cannot be empty")
        
        result = await clear_user_session(user_id)
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Clear session endpoint error: {e}")
        raise HTTPException(status_code=500, detail="Failed to clear session")


@router.get("/ai-chat/session/{user_id}")
async def get_session_endpoint(user_id: str):
    """
    Get user's current conversation session state
    
    Args:
        user_id: The user's unique identifier
        
    Returns:
        Current session information
    """
    try:
        if not user_id or not user_id.strip():
            raise HTTPException(status_code=400, detail="User ID cannot be empty")
        
        session = await get_user_session(user_id)
        return session
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Get session endpoint error: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve session")


@router.get("/ai-chat/analytics")
async def analytics_endpoint():
    """
    Get AI chat system analytics and statistics
    
    Returns:
        System analytics including session counts, states, and performance metrics
    """
    try:
        analytics = await get_chat_analytics()
        return analytics
        
    except Exception as e:
        logger.error(f"Analytics endpoint error: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve analytics")


