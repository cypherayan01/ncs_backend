"""
AI-Powered Chat Service for NCS Backend
Agentic, intelligent chatbot with no hardcoded patterns
"""

import re
import json
import logging
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from enum import Enum

from models.chat import ChatRequest, ChatResponse
from services.gpt_service import GPTService
from config.database import DatabasePool

logger = logging.getLogger(__name__)


class ConversationState(Enum):
    """Conversation states for the chatbot"""
    INITIAL = "initial"
    GATHERING_SKILLS = "gathering_skills"
    GATHERING_LOCATION = "gathering_location"
    GATHERING_EXPERIENCE = "gathering_experience"
    GATHERING_PREFERENCES = "gathering_preferences"
    SEARCHING = "searching"
    RESULTS_SHOWN = "results_shown"
    REFINING = "refining"
    COMPLETE = "complete"


class UserIntent(Enum):
    """User intent classification"""
    JOB_SEARCH = "job_search"
    SKILL_MENTION = "skill_mention"
    LOCATION_MENTION = "location_mention"
    EXPERIENCE_MENTION = "experience_mention"
    PREFERENCE_MENTION = "preference_mention"
    GREETING = "greeting"
    HELP = "help"
    CLARIFICATION = "clarification"
    CONFIRMATION = "confirmation"
    REJECTION = "rejection"
    MORE_RESULTS = "more_results"
    REFINE_SEARCH = "refine_search"
    UNKNOWN = "unknown"


class AIAgenticChatService:
    """
    Fully AI-powered chat service with agentic behavior
    No hardcoded patterns - everything is dynamically interpreted
    """
    
    def __init__(self, embedding_service, vector_store, gpt_service):
        self.gpt_service = gpt_service
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.user_sessions = {}  # Store conversation context per user
        self.conversation_memory = {}  # Long-term memory per user
        
    async def handle_chat_message(self, request: ChatRequest) -> ChatResponse:
        """
        Main entry point for handling chat messages
        Uses AI to understand and respond intelligently
        """
        # Generate a user ID if not provided (for anonymous users)
        import uuid
        user_id = request.user_id or f"anonymous_{str(uuid.uuid4())[:8]}"
        message = request.message.strip()
        
        try:
            # Get or create user session
            session = self._get_or_create_session(user_id)
            
            # Step 1: Understand user intent using AI
            intent_analysis = await self._analyze_intent(message, session)
            logger.info(f"AI Intent Analysis: {intent_analysis}")
            
            # Step 2: Extract entities using AI
            entities = await self._extract_entities(message, intent_analysis, session)
            logger.info(f"AI Entity Extraction: {entities}")
            
            # Step 3: Update conversation context
            session = self._update_session(session, intent_analysis, entities, message)
            
            # Step 4: Determine next action based on current state
            action = await self._determine_action(session, intent_analysis, entities)
            logger.info(f"AI Determined Action: {action}")
            
            # Step 5: Execute action and generate response
            response = await self._execute_action(action, session, entities)
            
            # Step 6: Save updated session
            self.user_sessions[user_id] = session
            
            return response
            
        except Exception as e:
            logger.error(f"AI Chat Service Error: {e}")
            return self._generate_error_response()
    
    async def _analyze_intent(self, message: str, session: Dict) -> Dict[str, Any]:
        """
        Use AI to analyze user intent without any hardcoded patterns
        """
        prompt = f"""
        Analyze the user's message and determine their intent in the context of a job search chatbot.
        
        Message: "{message}"
        
        Previous context:
        - Current state: {session.get('state', 'initial')}
        - Skills mentioned: {session.get('skills', [])}
        - Location mentioned: {session.get('location', None)}
        - Experience: {session.get('experience', None)}
        
        Classify the intent as one of:
        - job_search: User wants to search for jobs
        - skill_mention: User is mentioning their skills
        - location_mention: User is mentioning a location
        - if the mentioned location name doesnot come under India then return that time to file jobs in India only.
        - experience_mention: User is mentioning their experience
        - preference_mention: User is stating preferences (salary, job type, etc.)
        - greeting: User is greeting
        - help: User needs help or guidance
        - clarification: User is asking for clarification
        - confirmation: User is confirming something
        - rejection: User is rejecting or saying no
        - more_results: User wants more job results
        - refine_search: User wants to refine their search
        - unknown: Cannot determine intent
        
        Also provide:
        - confidence: Your confidence level (0-1)
        - sub_intent: Any specific sub-intent
        - context_needed: What additional context would help
        
        Return as JSON:
        {{
            "primary_intent": "intent_name",
            "confidence": 0.95,
            "sub_intent": "specific_detail",
            "context_needed": ["what_info_would_help"],
            "reasoning": "brief explanation"
        }}
        """
        
        try:
            result = await self.gpt_service.analyze_with_gpt(prompt, response_format="json")
            return json.loads(result) if isinstance(result, str) else result
        except Exception as e:
            logger.error(f"Intent analysis failed: {e}")
            return {
                "primary_intent": "unknown",
                "confidence": 0,
                "sub_intent": None,
                "context_needed": ["all"],
                "reasoning": "Failed to analyze"
            }
    
    async def _extract_entities(self, message: str, intent: Dict, session: Dict) -> Dict[str, Any]:
        """
        Use AI to extract entities without hardcoded patterns
        """
        prompt = f"""
        Extract relevant entities from the user's message for job search.
        
        Message: "{message}"
        Intent: {intent.get('primary_intent')}
        
        Context:
        - Previous skills: {session.get('skills', [])}
        - Previous location: {session.get('location', None)}
        
        Extract the following if present:
        1. Skills: Any technical or professional skills mentioned
        2. Location: Cities, states, or regions mentioned
        3. Experience: Years of experience, fresher status
        4. Job Type: Full-time, part-time, remote, contract
        5. Salary: Expected salary range
        6. Industry: Specific industry preferences
        7. Company: Specific company preferences
        8. Education: Educational qualifications
        
        Important:
        - For skills, identify both explicit skills (like "Python") and implicit skills from job titles (like "software developer" implies programming skills)
        - For locations, recognize variations (Mumbai/Bombay, Bangalore/Bengaluru)
        - For experience, understand contextual mentions ("just graduated" = fresher)
        
        Return as JSON:
        {{
            "skills": ["skill1", "skill2"],
            "location": {{
                "city": "city_name",
                "state": "state_name",
                "type": "onsite/remote/hybrid"
            }},
            "experience": {{
                "years": number_or_range,
                "level": "fresher/junior/mid/senior"
            }},
            "job_type": "full-time/part-time/contract/internship",
            "salary": {{
                "min": number,
                "max": number,
                "currency": "INR"
            }},
            "industry": ["industry1", "industry2"],
            "company": ["company1"],
            "education": ["qualification1"],
            "raw_extracts": {{
                "ambiguous": ["items needing clarification"]
            }}
        }}
        """
        
        try:
            result = await self.gpt_service.analyze_with_gpt(prompt, response_format="json")
            entities = json.loads(result) if isinstance(result, str) else result
            
            # Clean up empty values
            cleaned = {}
            for key, value in entities.items():
                if value and value != [] and value != {} and value != "":
                    cleaned[key] = value
            
            return cleaned
        except Exception as e:
            logger.error(f"Entity extraction failed: {e}")
            return {}
    
    def _get_or_create_session(self, user_id: str) -> Dict[str, Any]:
        """Get existing session or create new one"""
        if user_id not in self.user_sessions:
            self.user_sessions[user_id] = {
                "user_id": user_id,
                "state": ConversationState.INITIAL.value,
                "skills": [],
                "location": None,
                "experience": None,
                "preferences": {},
                "search_history": [],
                "conversation_history": [],
                "created_at": datetime.now().isoformat(),
                "last_activity": datetime.now().isoformat(),
                "context_complete": False,
                "pending_clarifications": []
            }
        
        session = self.user_sessions[user_id]
        session["last_activity"] = datetime.now().isoformat()
        return session
    
    def _update_session(self, session: Dict, intent: Dict, entities: Dict, message: str) -> Dict:
        """Update session with new information"""
        
        # Add to conversation history
        session["conversation_history"].append({
            "message": message,
            "intent": intent.get("primary_intent"),
            "entities": entities,
            "timestamp": datetime.now().isoformat()
        })
        
        # Update skills - preserve existing ones
        if entities.get("skills"):
            existing_skills = set(session.get("skills", []))
            new_skills = set(entities["skills"])
            session["skills"] = list(existing_skills | new_skills)
        
        # Update location - preserve if not overridden
        if entities.get("location"):
            if isinstance(entities["location"], dict):
                session["location"] = entities["location"]
            else:
                # Handle simple string location
                session["location"] = {"city": entities["location"]}
        
        # Update experience
        if entities.get("experience"):
            session["experience"] = entities["experience"]
        
        # Update preferences
        if not session.get("preferences"):
            session["preferences"] = {}
            
        if entities.get("job_type"):
            session["preferences"]["job_type"] = entities["job_type"]
        if entities.get("salary"):
            session["preferences"]["salary"] = entities["salary"]
        if entities.get("industry"):
            session["preferences"]["industry"] = entities["industry"]
        
        # Check if we have enough context for search
        session["context_complete"] = self._is_context_complete(session)
        
        return session
    
    def _is_context_complete(self, session: Dict) -> bool:
        """Check if we have enough information to perform a search"""
        has_skills = len(session.get("skills", [])) > 0
        has_location = session.get("location") is not None
        
        # We can search with just skills OR just location OR both
        return has_skills or has_location
    
    async def _determine_action(self, session: Dict, intent: Dict, entities: Dict) -> Dict[str, Any]:
        """
        Determine the next action based on current context
        This is where the agentic behavior happens
        """
        # Get recent conversation history for context
        recent_history = session.get("conversation_history", [])[-3:]  # Last 3 messages
        history_summary = [f"User: {h.get('message', '')} | Intent: {h.get('intent', '')}" for h in recent_history]
        
        prompt = f"""
        Determine the best next action for the job search chatbot.
        
        Current Context:
        - User Intent: {intent.get('primary_intent')}
        - Confidence: {intent.get('confidence')}
        - Current State: {session.get('state')}
        - Skills Collected: {session.get('skills', [])}
        - Location: {session.get('location')}
        - Experience: {session.get('experience')}
        - Preferences: {session.get('preferences', {})}
        - Context Complete: {session.get('context_complete')}
        
        Recent Conversation History:
        {chr(10).join(history_summary)}
        
        New Entities Found:
        {json.dumps(entities, indent=2)}
        
        IMPORTANT RULES:
        1. If we have skills OR location, we can perform_search immediately but that location should be under India only or else give response to search in India Only .
        2. Don't ask for location if user only wants skill-based search
        3. Don't ask for skills if user only wants location-based search
        4. Remember information from previous messages in the conversation
        5. If context_complete is True, perform_search
        6. Always understand the indent of the user carefully before taking any action.
        7. Indent should be job search based on location ,skill or both. If you are not sure then clarify the ambiguity first.
        Available Actions:
        1. ask_for_skills - Ask user about their skills (only if no skills and no location)
        2. ask_for_location - Ask user about preferred location (only if no skills and no location)
        3. ask_for_experience - Ask about experience level (optional)
        4. ask_for_preferences - Ask about job preferences (optional)
        5. clarify_ambiguity - Clarify ambiguous information
        6. perform_search - Search for jobs (if we have skills OR location)
        7. show_results - Display job results
        8. refine_search - Help refine search criteria
        9. provide_help - Provide guidance
        10. acknowledge_greeting - Respond to greeting
        11. request_more_info - Ask for more information (only if absolutely necessary)
        
        Return as JSON:
        {{
            "action": "action_name",
            "new_state": "state_name", 
            "parameters": {{}},
            "information_priority": [],
            "reasoning": "why this action"
        }}
        """
        
        try:
            result = await self.gpt_service.analyze_with_gpt(prompt, response_format="json")
            return json.loads(result) if isinstance(result, str) else result
        except Exception as e:
            logger.error(f"Action determination failed: {e}")
            # Simple deterministic logic without fallback
            if session.get("context_complete"):
                return {
                    "action": "perform_search",
                    "new_state": ConversationState.SEARCHING.value,
                    "parameters": {},
                    "information_priority": [],
                    "reasoning": "Have enough information to search"
                }
            elif not session.get("skills") and not session.get("location"):
                return {
                    "action": "ask_for_skills",
                    "new_state": ConversationState.GATHERING_SKILLS.value,
                    "parameters": {},
                    "information_priority": ["skills"],
                    "reasoning": "Need basic information to start"
                }
            else:
                return {
                    "action": "perform_search", 
                    "new_state": ConversationState.SEARCHING.value,
                    "parameters": {},
                    "information_priority": [],
                    "reasoning": "Have sufficient information to search"
                }
    
    async def _execute_action(self, action: Dict, session: Dict, entities: Dict) -> ChatResponse:
        """Execute the determined action and generate response"""
        action_name = action.get("action")
        parameters = action.get("parameters", {})
        
        # Update session state
        session["state"] = action.get("new_state", session.get("state"))
        
        # Execute action
        if action_name == "ask_for_skills":
            return await self._ask_for_skills(session)
        elif action_name == "ask_for_location":
            return await self._ask_for_location(session)
        elif action_name == "ask_for_experience":
            return await self._ask_for_experience(session)
        elif action_name == "ask_for_preferences":
            return await self._ask_for_preferences(session, parameters)
        elif action_name == "clarify_ambiguity":
            return await self._clarify_ambiguity(session, entities)
        elif action_name == "perform_search":
            return await self._perform_job_search(session)
        elif action_name == "show_results":
            return await self._show_search_results(session)
        elif action_name == "refine_search":
            return await self._help_refine_search(session)
        elif action_name == "provide_help":
            return await self._provide_help(session)
        elif action_name == "acknowledge_greeting":
            return await self._handle_greeting(session)
        elif action_name == "request_more_info":
            return await self._request_more_information(session, action)
        else:
            return await self._handle_unknown_action(session)
    
    async def _ask_for_skills(self, session: Dict) -> ChatResponse:
        """Ask user about their skills intelligently"""
        prompt = f"""
        Generate a natural, conversational question to ask about the user's skills for job search.
        
        Context:
        - This is {'the first interaction' if len(session.get('conversation_history', [])) <= 1 else 'a follow-up question'}
        - Skills already mentioned: {session.get('skills', [])}
        
        Create a friendly, helpful question that:
        1. Acknowledges any skills already mentioned
        2. Asks for more specific information if needed
        3. Provides helpful examples relevant to Indian job market
        4. Is encouraging and supportive
        
        Keep it concise and natural. Maximum 2-3 sentences.
        """
        
        response_text = await self.gpt_service.generate_response(prompt)
        
        return ChatResponse(
            response=response_text,
            message_type="text",
            chat_phase="gathering_info",
            suggestions=self._generate_skill_suggestions()
        )
    
    async def _ask_for_location(self, session: Dict) -> ChatResponse:
        """Ask user about their preferred location"""
        prompt = f"""
        Generate a natural question asking about job location preference.
        
        Context:
        - User has skills: {', '.join(session.get('skills', [])[:3])}
        - No location mentioned yet
        
        Create a friendly question that:
        1. References their skills if relevant
        2. Asks about location preference
        3. Mentions remote work as an option
        
        Keep it concise and conversational.
        """
        
        response_text = await self.gpt_service.generate_response(prompt)
        
        return ChatResponse(
            response=response_text,
            message_type="text",
            chat_phase="gathering_info",
            suggestions=["Mumbai", "Bangalore", "Delhi", "Remote work", "Any location"]
        )
    
    async def _ask_for_experience(self, session: Dict) -> ChatResponse:
        """Ask about experience level"""
        prompt = f"""
        Generate a natural question about the user's experience level.
        
        Context:
        - Skills: {', '.join(session.get('skills', [])[:3])}
        - Location: {session.get('location', {}).get('city', 'Not specified')}
        
        Ask about their experience in a friendly, non-intimidating way.
        Mention that fresher positions are also available.
        
        Keep it brief and encouraging.
        """
        
        response_text = await self.gpt_service.generate_response(prompt)
        
        return ChatResponse(
            response=response_text,
            message_type="text",
            chat_phase="gathering_info",
            suggestions=["Fresher", "1-2 years", "3-5 years", "5+ years", "10+ years"]
        )
    
    async def _ask_for_preferences(self, session: Dict, parameters: Dict) -> ChatResponse:
        """Ask about specific preferences"""
        preference_type = parameters.get("preference_type", "general")
        
        prompt = f"""
        Ask about the user's {preference_type} preferences for job search.
        
        Context:
        - Skills: {', '.join(session.get('skills', [])[:3])}
        - Location: {session.get('location', {}).get('city', 'Not specified')}
        
        Ask in a conversational way about their {preference_type} preferences.
        Keep it optional and mention they can skip if not important.
        
        Be brief and friendly.
        """
        
        response_text = await self.gpt_service.generate_response(prompt)
        
        suggestions = {
            "salary": ["₹3-5 LPA", "₹5-10 LPA", "₹10-15 LPA", "Skip"],
            "job_type": ["Full-time", "Part-time", "Contract", "Remote", "Skip"],
            "general": ["Skip preferences", "Salary range", "Job type", "Industry"]
        }
        
        return ChatResponse(
            response=response_text,
            message_type="text",
            chat_phase="gathering_info",
            suggestions=suggestions.get(preference_type, suggestions["general"])
        )
    
    async def _perform_job_search(self, session: Dict) -> ChatResponse:
        """Perform the actual job search"""
        try:
            # Import necessary database functions
            from db.job_repository import get_complete_job_details
            
            skills = session.get("skills", [])
            location = session.get("location", {})
            
            # Build search query
            search_query = " ".join(skills)
            if location:
                city = location.get("city", "")
                state = location.get("state", "")
                location_str = city or state
            else:
                location_str = ""
            
            # Case 1: Skills-based search
            if skills:
                # Expand skills using GPT
                skills_text = await self.gpt_service.expand_skills_text(skills)
                skills_embedding = await self.embedding_service.get_embedding(skills_text)
                similar_jobs = await self.vector_store.search_similar_jobs(skills_embedding, top_k=50)
                
                if similar_jobs:
                    # Re-rank with GPT
                    ranked_jobs = await self.gpt_service.rerank_jobs(skills, similar_jobs)
                    ranked_jobs.sort(key=lambda job: job.get("match_percentage", 0), reverse=True)
                    
                    # Filter by location if specified
                    if location_str:
                        filtered_jobs = []
                        for job in ranked_jobs:
                            job_location = f"{job.get('statename', '')} {job.get('districtname', '')}".lower()
                            if location_str.lower() in job_location:
                                filtered_jobs.append(job)
                        ranked_jobs = filtered_jobs if filtered_jobs else ranked_jobs[:10]
                    
                    # Get complete job details
                    job_ids = [job["ncspjobid"] for job in ranked_jobs[:20]]
                    complete_jobs = await get_complete_job_details(job_ids)
                    
                    # Format jobs
                    formatted_jobs = self._format_job_results(ranked_jobs[:10], complete_jobs)
                    
                    # Generate response
                    response_text = await self._generate_results_message(session, len(formatted_jobs))
                    
                    # Save to session
                    session["last_search_results"] = formatted_jobs
                    session["state"] = ConversationState.RESULTS_SHOWN.value
                    
                    return ChatResponse(
                        response=response_text,
                        message_type="jobs",
                        chat_phase="job_results",
                        jobs=formatted_jobs
                    )
            
            # Case 2: Location-only search
            elif location_str:
                async with DatabasePool.acquire() as conn:
                    query = """
                        SELECT ncspjobid, title, organization_name, statename, districtname,
                               keywords, description, avewage, aveexp, functionalrolename, industryname
                        FROM vacancies_summary 
                        WHERE LOWER(statename) LIKE LOWER($1) OR LOWER(districtname) LIKE LOWER($1)
                        LIMIT 30
                    """
                    
                    location_pattern = f"%{location_str}%"
                    rows = await conn.fetch(query, location_pattern)
                    
                    if rows:
                        jobs = [dict(row) for row in rows]
                        response_text = await self._generate_results_message(session, len(jobs))
                        
                        session["last_search_results"] = jobs
                        session["state"] = ConversationState.RESULTS_SHOWN.value
                        
                        return ChatResponse(
                            response=response_text,
                            message_type="jobs",
                            chat_phase="job_results",
                            jobs=jobs
                        )
            
            # No results found
            return await self._handle_no_results(session)
            
        except Exception as e:
            logger.error(f"Job search failed: {e}")
            raise e
    
    def _format_job_results(self, ranked_jobs: List[Dict], complete_jobs: List[Dict]) -> List[Dict]:
        """Format job results for display"""
        formatted_jobs = []
        for job_data in ranked_jobs:
            complete_job = next((j for j in complete_jobs if j["ncspjobid"] == job_data["ncspjobid"]), {})
            
            formatted_job = {
                "ncspjobid": job_data["ncspjobid"],
                "title": job_data["title"],
                "match_percentage": job_data.get("match_percentage", 75),
                "match_reason": job_data.get("match_reason"),
                "organization_name": complete_job.get("organization_name"),
                "statename": complete_job.get("statename"),
                "districtname": complete_job.get("districtname"),
                "keywords": complete_job.get("keywords"),
                "description": complete_job.get("description"),
                "avewage": complete_job.get("avewage"),
                "aveexp": complete_job.get("aveexp"),
                "functionalrolename": complete_job.get("functionalrolename"),
                "industryname": complete_job.get("industryname")
            }
            formatted_jobs.append(formatted_job)
        
        return formatted_jobs
    
    async def _generate_results_message(self, session: Dict, num_results: int) -> str:
        """Generate a natural message about search results"""
        prompt = f"""
        Generate a brief, positive message about finding job results.
        
        Context:
        - Found {num_results} jobs
        - User skills: {', '.join(session.get('skills', [])[:3])}
        - Location: {session.get('location', {}).get('city', 'various locations')}
        
        Create a short, encouraging message (1-2 sentences max) that:
        1. Mentions the number of opportunities found
        2. References their skills or location if relevant
        3. Is positive and encouraging
        
        Keep it very brief and professional.
        """
        
        return await self.gpt_service.generate_response(prompt)
    
    async def _handle_no_results(self, session: Dict) -> ChatResponse:
        """Handle case when no results are found"""
        return ChatResponse(
            response="No jobs available.",
            message_type="text",
            chat_phase="no_results"
        )
    
    async def _help_refine_search(self, session: Dict) -> ChatResponse:
        """Help user refine their search"""
        prompt = f"""
        Generate a message to help the user refine their job search.
        
        Current search:
        - Skills: {', '.join(session.get('skills', []))}
        - Location: {session.get('location', {}).get('city', 'Not specified')}
        - Results found: {len(session.get('last_search_results', []))}
        
        Suggest ways to:
        1. Broaden or narrow the search
        2. Add or remove criteria
        3. Try different approaches
        
        Be helpful and constructive.
        """
        
        response_text = await self.gpt_service.generate_response(prompt)
        
        return ChatResponse(
            response=response_text,
            message_type="text",
            chat_phase="refining",
            suggestions=["Add more skills", "Change location", "Adjust experience", "Show all results"]
        )
    
    async def _provide_help(self, session: Dict) -> ChatResponse:
        """Provide help and guidance"""
        return ChatResponse(
            response="I can help you find jobs in three ways:\n\n1. **Tell me your skills** - I'll find matching positions\n2. **Share your location** - I'll show local opportunities\n3. **Both skills and location** - I'll find the best matches\n\nWhat would you like to start with?",
            message_type="text",
            chat_phase="help",
            suggestions=["Share my skills", "Search by location", "Upload CV", "Browse all jobs"]
        )
    
    async def _handle_greeting(self, session: Dict) -> ChatResponse:
        """Handle user greeting"""
        greetings = [
            "Hello! I'm here to help you find your ideal job. What skills do you have?",
            "Hi there! Let's find you some great job opportunities. What are you skilled in?",
            "Welcome! I can help you discover job openings. What's your area of expertise?",
        ]
        
        import random
        response_text = random.choice(greetings)
        
        return ChatResponse(
            response=response_text,
            message_type="text",
            chat_phase="greeting",
            suggestions=["I'm a developer", "Customer service", "Data entry", "Fresh graduate"]
        )
    
    async def _request_more_information(self, session: Dict, action: Dict) -> ChatResponse:
        """Request more information from user"""
        priorities = action.get("information_priority", [])
        
        if not priorities:
            priorities = ["skills" if not session.get("skills") else "location"]
        
        next_info = priorities[0]
        
        if next_info == "skills":
            return await self._ask_for_skills(session)
        elif next_info == "location":
            return await self._ask_for_location(session)
        elif next_info == "experience":
            return await self._ask_for_experience(session)
        else:
            return await self._ask_for_preferences(session, {"preference_type": next_info})
    
    async def _clarify_ambiguity(self, session: Dict, entities: Dict) -> ChatResponse:
        """Clarify ambiguous information"""
        ambiguous = entities.get("raw_extracts", {}).get("ambiguous", [])
        
        if ambiguous:
            prompt = f"""
            Generate a clarification question for ambiguous information.
            
            Ambiguous items: {ambiguous}
            Context: Job search chatbot
            
            Create a natural question to clarify what the user meant.
            Keep it brief and specific.
            """
            
            response_text = await self.gpt_service.generate_response(prompt)
        else:
            response_text = "Could you please clarify what you meant? I want to make sure I understand correctly."
        
        return ChatResponse(
            response=response_text,
            message_type="text",
            chat_phase="clarification",
            suggestions=["Yes", "No", "Let me explain", "Skip this"]
        )
    
    async def _handle_unknown_action(self, session: Dict) -> ChatResponse:
        """Handle unknown or fallback actions"""
        return ChatResponse(
            response="I'm here to help you find jobs. You can tell me about your skills, preferred location, or ask me to search for specific types of positions.",
            message_type="text",
            chat_phase="unknown",
            suggestions=["Search for jobs", "Tell you my skills", "Help", "Start over"]
        )
    
    def _generate_skill_suggestions(self) -> List[str]:
        """Generate dynamic skill suggestions based on context"""
        common_skills = [
            "Python Developer",
            "Data Entry",
            "Customer Service",
            "Sales Executive",
            "Accountant",
            "React Developer",
            "Digital Marketing",
            "HR Executive"
        ]
        
        import random
        return random.sample(common_skills, min(4, len(common_skills)))
    
    def _generate_error_response(self) -> ChatResponse:
        """Generate error response"""
        return ChatResponse(
            response="I apologize, but I'm having trouble understanding. Could you please rephrase your request? You can ask about jobs by skills, location, or both.",
            message_type="text",
            chat_phase="error",
            suggestions=["Search by skills", "Search by location", "Help", "Start over"]
        )
    
    def clear_user_session(self, user_id: str):
        """Clear a user's session data"""
        if user_id in self.user_sessions:
            del self.user_sessions[user_id]
        if user_id in self.conversation_memory:
            del self.conversation_memory[user_id]