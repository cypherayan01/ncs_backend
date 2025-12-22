"""
AI-Powered Chat Controller
Handles chat requests using the intelligent AI chat service
"""

import logging
from typing import Optional

from fastapi import HTTPException

from models.chat import ChatRequest, ChatResponse
from services.ai_chat_service import AIAgenticChatService

logger = logging.getLogger(__name__)

# Global service instance
ai_chat_service: Optional[AIAgenticChatService] = None


def init_ai_chat_service(embedding_service=None, vector_store=None, gpt_service=None):
    """Initialize the AI chat service with shared services"""
    global ai_chat_service
    ai_chat_service = AIAgenticChatService(
        embedding_service=embedding_service,
        vector_store=vector_store, 
        gpt_service=gpt_service
    )
    logger.info("AI Chat Service initialized successfully")


async def handle_ai_chat_message(request: ChatRequest) -> ChatResponse:
    """
    Handle incoming chat messages using the AI-powered service
    
    Args:
        request: The chat request containing user message and context
        
    Returns:
        ChatResponse with intelligent response and suggestions
    """
    
    if not ai_chat_service:
        logger.error("AI Chat Service not initialized")
        raise HTTPException(status_code=500, detail="Chat service not available")
    
    try:
        logger.info(f"Processing AI chat request from user: {request.user_id}")
        logger.info(f"Message: {request.message}")
        
        # Process the message through the AI service
        response = await ai_chat_service.handle_chat_message(request)
        
        logger.info(f"AI response generated: {response.message_type}")
        
        return response
        
    except Exception as e:
        logger.error(f"AI chat processing failed: {e}")
        
        # Return a graceful error response
        return ChatResponse(
            response="I apologize, but I'm having trouble understanding your request. Could you please rephrase it? I can help you find jobs by skills or location.",
            message_type="text",
            chat_phase="error",
            suggestions=["Search by skills", "Search by location", "Upload CV", "Get help"]
        )


async def clear_user_session(user_id: str) -> dict:
    """
    Clear a user's conversation session
    
    Args:
        user_id: The user's ID
        
    Returns:
        Success message
    """
    
    if not ai_chat_service:
        logger.error("AI Chat Service not initialized")
        raise HTTPException(status_code=500, detail="Chat service not available")
    
    try:
        ai_chat_service.clear_user_session(user_id)
        logger.info(f"Cleared session for user: {user_id}")
        
        return {"message": "Session cleared successfully", "user_id": user_id}
        
    except Exception as e:
        logger.error(f"Failed to clear session for user {user_id}: {e}")
        raise HTTPException(status_code=500, detail="Failed to clear session")


async def get_user_session(user_id: str) -> dict:
    """
    Get a user's current conversation session state
    
    Args:
        user_id: The user's ID
        
    Returns:
        Session information
    """
    
    if not ai_chat_service:
        logger.error("AI Chat Service not initialized")
        raise HTTPException(status_code=500, detail="Chat service not available")
    
    try:
        session = ai_chat_service.user_sessions.get(user_id, {})
        
        # Return sanitized session info (no sensitive data)
        sanitized_session = {
            "user_id": session.get("user_id"),
            "state": session.get("state"),
            "skills": session.get("skills", []),
            "location": session.get("location"),
            "context_complete": session.get("context_complete", False),
            "last_activity": session.get("last_activity"),
            "conversation_length": len(session.get("conversation_history", []))
        }
        
        return sanitized_session
        
    except Exception as e:
        logger.error(f"Failed to get session for user {user_id}: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve session")


async def get_chat_analytics() -> dict:
    """
    Get chat system analytics
    
    Returns:
        Analytics data about the chat system
    """
    
    if not ai_chat_service:
        logger.error("AI Chat Service not initialized")
        raise HTTPException(status_code=500, detail="Chat service not available")
    
    try:
        total_sessions = len(ai_chat_service.user_sessions)
        active_sessions = sum(1 for session in ai_chat_service.user_sessions.values() 
                             if session.get("context_complete", False))
        
        # Calculate state distribution
        state_counts = {}
        for session in ai_chat_service.user_sessions.values():
            state = session.get("state", "unknown")
            state_counts[state] = state_counts.get(state, 0) + 1
        
        return {
            "total_sessions": total_sessions,
            "active_sessions": active_sessions,
            "state_distribution": state_counts,
            "service_status": "running"
        }
        
    except Exception as e:
        logger.error(f"Failed to get analytics: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve analytics")