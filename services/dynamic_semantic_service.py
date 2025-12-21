import re
import json
import logging
import asyncio
from typing import List, Dict, Any, Set, Optional, Tuple
from dataclasses import dataclass
from difflib import SequenceMatcher
import Levenshtein

import openai
from openai import AzureOpenAI
from services.cache_manager import cached_search_results

logger = logging.getLogger(__name__)


@dataclass
class SemanticMatch:
    """Represents a semantic match result"""
    original_term: str
    matched_terms: List[str]
    confidence: float
    match_type: str  # 'exact', 'corrected', 'semantic', 'dynamic'
    explanation: str
    sector_context: Optional[str] = None


class DynamicSemanticService:
    """Fully dynamic semantic search service using AI for all skill understanding"""
    
    def __init__(self, azure_openai_api_key: str):
        import os
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        if endpoint and not endpoint.endswith('/'):
            endpoint = endpoint + '/'
        # Initialize Azure OpenAI client
        self.openai_client = AzureOpenAI(
            api_key=azure_openai_api_key,
            api_version=os.getenv('AZURE_OPENAI_VERSION', '2023-05-15'),
            azure_endpoint=endpoint
        )
        self.gpt_deployment = os.getenv('AZURE_GPT_DEPLOYMENT', 'gpt-4o')
        logger.info(f"Endpoint: {endpoint}")

    async def enhance_search_with_ai(self, query_skills: List[str], sector_context: str = None) -> Dict[str, Any]:
        """Main method to enhance search using AI for complete skill understanding"""
        
        enhanced_skills = set(query_skills)
        all_matches = {}
        processing_log = []
        
        for skill in query_skills:
            skill_matches = []
            
            # Use AI for everything - correction, expansion, and understanding
            try:
                ai_analysis = await self._comprehensive_ai_analysis(skill, sector_context)
                
                # Add corrected version if different
                if ai_analysis.get('corrected_term') and ai_analysis['corrected_term'] != skill:
                    skill_matches.append(SemanticMatch(
                        original_term=skill,
                        matched_terms=[ai_analysis['corrected_term']],
                        confidence=ai_analysis.get('correction_confidence', 0.9),
                        match_type='corrected',
                        explanation=f"AI correction: '{skill}' → '{ai_analysis['corrected_term']}'"
                    ))
                    # Use corrected version for further processing
                    skill = ai_analysis['corrected_term']
                
                # Add semantic expansions
                if ai_analysis.get('related_skills'):
                    skill_matches.append(SemanticMatch(
                        original_term=skill,
                        matched_terms=ai_analysis['related_skills'],
                        confidence=ai_analysis.get('expansion_confidence', 0.8),
                        match_type='semantic',
                        explanation=ai_analysis.get('explanation', 'AI-identified related skills'),
                        sector_context=sector_context
                    ))
                
                # Add alternative names/variations
                if ai_analysis.get('alternative_names'):
                    skill_matches.append(SemanticMatch(
                        original_term=skill,
                        matched_terms=ai_analysis['alternative_names'],
                        confidence=ai_analysis.get('alternatives_confidence', 0.85),
                        match_type='dynamic',
                        explanation='AI-identified alternative names and variations'
                    ))
                
                processing_log.append(f"AI analysis for '{skill}': {len(skill_matches)} match groups")
                
            except Exception as e:
                logger.error(f"AI analysis failed for '{skill}': {e}")
                processing_log.append(f"AI analysis failed for '{skill}': {str(e)}")
                
                # No fallback - if AI fails, we just use the original skill
                skill_matches = []
            
            # Collect all enhanced skills
            for match in skill_matches:
                enhanced_skills.update(match.matched_terms)
            
            all_matches[skill] = skill_matches
        
        return {
            'original_skills': query_skills,
            'enhanced_skills': list(enhanced_skills),
            'semantic_matches': {k: [match.__dict__ for match in v] for k, v in all_matches.items()},
            'expansion_count': len(enhanced_skills) - len(query_skills),
            'sector_context': sector_context,
            'processing_log': processing_log
        }

    @cached_search_results(ttl=3600)  # Cache for 1 hour
    async def _comprehensive_ai_analysis(self, skill: str, sector_context: str = None) -> Dict[str, Any]:
        """Complete AI analysis for skill correction, expansion, and understanding"""
        
        context_info = f" in the {sector_context} sector" if sector_context else ""
        
        prompt = f"""
        Analyze the skill/term: "{skill}"{context_info}

        I need you to provide comprehensive analysis:

        1. **CORRECTION**: Check if this might be a typo or misspelling of a common skill/technology
        2. **UNDERSTANDING**: What does this skill actually refer to?
        3. **EXPANSION**: What related skills, technologies, and concepts are relevant?
        4. **ALTERNATIVES**: Different names/variations for the same concept
        5. **CONTEXT**: How this fits in job market and career contexts

        Be practical and focus on terms that would actually appear in job postings and resumes.

        Return ONLY a JSON object:
        {{
            "corrected_term": "corrected version if needed, or original if correct",
            "correction_confidence": 0.95,
            "is_valid_skill": true,
            "skill_category": "programming_language|framework|soft_skill|domain_knowledge|tool|etc",
            "related_skills": ["skill1", "skill2", "skill3"],
            "alternative_names": ["alt1", "alt2"],
            "expansion_confidence": 0.8,
            "alternatives_confidence": 0.9,
            "explanation": "Why these skills are related and relevant",
            "job_market_relevance": "How relevant this is in current job market",
            "common_job_titles": ["title1", "title2"]
        }}

        If the term seems completely unrelated to job skills, set "is_valid_skill": false.
        Limit related_skills to 8-10 most relevant items.
        """

        try:
            response = await self.openai_client.chat.completions.create(
                model=self.gpt_deployment,  # Using Azure deployment
                messages=[
                    {
                        "role": "system", 
                        "content": "You are an expert in job market analysis, technology skills, and career development. You understand typos, skill variations, and industry terminology across all sectors. Return only valid JSON."
                    },
                    {"role": "user", "content": prompt}
                ],
                temperature=0.2,  # Lower temperature for more consistent corrections
                max_tokens=500
            )

            content = response.choices[0].message.content.strip()
            
            # Clean JSON response
            content = re.sub(r'```json\s*', '', content)
            content = re.sub(r'\s*```', '', content)
            
            ai_analysis = json.loads(content)
            
            # Validate the analysis
            if not ai_analysis.get('is_valid_skill', True):
                logger.info(f"AI determined '{skill}' is not a valid job skill")
                return {
                    'corrected_term': skill,
                    'correction_confidence': 1.0,
                    'related_skills': [],
                    'alternative_names': [],
                    'explanation': 'Term not recognized as job-relevant skill'
                }
            
            return ai_analysis

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse AI analysis for '{skill}': {e}")
            logger.error(f"Raw response: {content}")
            raise
        except Exception as e:
            logger.error(f"AI analysis failed for '{skill}': {e}")
            raise

    async def get_sector_specific_expansion(self, skill: str, sector_name: str) -> Dict[str, Any]:
        """Get sector-specific skill expansions using AI"""
        
        prompt = f"""
        For the skill "{skill}" specifically in the {sector_name} sector:

        1. How is this skill specifically used/applied in {sector_name}?
        2. What complementary skills are commonly required alongside this in {sector_name}?
        3. What tools/technologies are typically used with this skill in {sector_name}?
        4. What are common job titles that require this skill in {sector_name}?

        Return JSON:
        {{
            "sector_specific_applications": ["how skill is used in this sector"],
            "complementary_skills": ["skills commonly paired with this"],
            "sector_tools": ["tools/tech commonly used in this sector with this skill"],
            "common_job_titles": ["job titles in this sector"],
            "industry_variations": ["how this skill might be named differently in this sector"],
            "confidence": 0.85,
            "explanation": "detailed context for this sector"
        }}

        Focus on practical, real-world applications in {sector_name}.
        """

        try:
            response = await self.openai_client.chat.completions.create(
                model=self.gpt_deployment,
                messages=[
                    {
                        "role": "system", 
                        "content": f"You are an expert recruiter specializing in the {sector_name} sector. You understand how different skills apply specifically to this industry."
                    },
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=400
            )

            content = response.choices[0].message.content.strip()
            content = re.sub(r'```json\s*', '', content)
            content = re.sub(r'\s*```', '', content)
            
            return json.loads(content)

        except Exception as e:
            logger.error(f"Sector-specific expansion failed for '{skill}' in {sector_name}: {e}")
            return {}

    async def smart_autocomplete(self, partial_skill: str, context_skills: List[str] = None, sector_context: str = None, limit: int = 10) -> List[Dict[str, Any]]:
        """AI-powered autocomplete with full context awareness"""
        
        if len(partial_skill.strip()) < 2:
            return []
        
        # Build comprehensive context
        context_info = ""
        if context_skills:
            context_info += f"User has also searched for: {', '.join(context_skills)}. "
        if sector_context:
            context_info += f"Context: {sector_context} sector. "
        
        prompt = f"""
        A user is typing "{partial_skill}" in a job search.
        {context_info}

        Suggest the 10 most likely skill completions considering:
        1. Common typos and what they might be trying to type
        2. Popular job skills that start with or contain these letters
        3. Context from their other searches
        4. Current job market trends
        5. Skills relevant to the sector if specified

        Think about what someone would ACTUALLY be searching for.

        Return JSON:
        {{
            "suggestions": [
                {{
                    "skill": "complete skill name",
                    "confidence": 0.9,
                    "reason": "why this suggestion makes sense",
                    "category": "programming|soft_skill|tool|domain_knowledge|etc"
                }}
            ]
        }}

        Order by likelihood that this is what the user intended to type.
        """

        try:
            response = await self.openai_client.chat.completions.create(
                model=self.gpt_deployment,
                messages=[
                    {
                        "role": "system", 
                        "content": "You are an expert at understanding what job seekers are trying to search for, including handling typos and context. Return only valid JSON."
                    },
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,  # Low temperature for consistent autocomplete
                max_tokens=400
            )

            content = response.choices[0].message.content.strip()
            content = re.sub(r'```json\s*', '', content)
            content = re.sub(r'\s*```', '', content)
            
            data = json.loads(content)
            return data.get('suggestions', [])[:limit]

        except Exception as e:
            logger.error(f"Smart autocomplete failed for '{partial_skill}': {e}")
            return []

    async def validate_and_enhance_skills(self, skills: List[str]) -> Dict[str, Any]:
        """Validate a list of skills and enhance with AI understanding"""
        
        prompt = f"""
        Analyze this list of skills: {skills}

        For each skill:
        1. Is it a valid, recognizable job skill?
        2. Are there any obvious typos or corrections needed?
        3. Are there missing complementary skills that would make sense to add?
        4. How do these skills work together (if at all)?

        Return JSON:
        {{
            "skill_analysis": {{
                "original_skill": {{
                    "is_valid": true,
                    "corrected_version": "skill or original if correct",
                    "confidence": 0.9,
                    "category": "skill category"
                }}
            }},
            "skill_synergies": ["combinations that work well together"],
            "missing_complementary": ["skills that would complement this set"],
            "overall_coherence": 0.8,
            "career_paths": ["possible career directions with these skills"],
            "recommendations": ["suggestions to improve this skill set"]
        }}

        Focus on practical job market value and real career applications.
        """

        try:
            response = await self.openai_client.chat.completions.create(
                model=self.gpt_deployment,
                messages=[
                    {
                        "role": "system", 
                        "content": "You are a career counselor and skills assessment expert. Analyze skill sets for career value and market relevance."
                    },
                    {"role": "user", "content": prompt}
                ],
                temperature=0.2,
                max_tokens=600
            )

            content = response.choices[0].message.content.strip()
            content = re.sub(r'```json\s*', '', content)
            content = re.sub(r'\s*```', '', content)
            
            return json.loads(content)

        except Exception as e:
            logger.error(f"Skill validation failed: {e}")
            return {'error': 'Validation failed'}

    async def explain_skill_relevance(self, skill: str, job_description: str) -> Dict[str, Any]:
        """AI explanation of why a skill is relevant to a specific job"""
        
        prompt = f"""
        Skill: "{skill}"
        Job Description: "{job_description[:800]}..."

        Analyze the relevance of this skill to this specific job:

        1. How directly is this skill mentioned or implied?
        2. What specific tasks/responsibilities would use this skill?
        3. How critical is this skill for success in this role?
        4. What level of proficiency would be expected?

        Return JSON:
        {{
            "relevance_score": 0.85,
            "relevance_level": "critical|important|helpful|minimal",
            "specific_applications": ["how this skill would be used in this role"],
            "job_responsibilities": ["which responsibilities require this skill"],
            "proficiency_expected": "beginner|intermediate|advanced|expert",
            "explanation": "detailed analysis of relevance",
            "keywords_found": ["job description keywords related to this skill"]
        }}
        """

        try:
            response = await self.openai_client.chat.completions.create(
                model=self.gpt_deployment,
                messages=[
                    {
                        "role": "system", 
                        "content": "You are an expert at analyzing job requirements and skill matching. Provide accurate assessment of skill relevance."
                    },
                    {"role": "user", "content": prompt}
                ],
                temperature=0.2,
                max_tokens=300
            )

            content = response.choices[0].message.content.strip()
            content = re.sub(r'```json\s*', '', content)
            content = re.sub(r'\s*```', '', content)
            
            return json.loads(content)

        except Exception as e:
            logger.error(f"Skill relevance analysis failed: {e}")
            return {
                'relevance_score': 0.5,
                'relevance_level': 'unknown',
                'explanation': f"Unable to analyze relevance of {skill}",
                'specific_applications': [],
                'job_responsibilities': []
            }