import re
import json
import logging
from typing import List, Dict, Any, Optional
from functools import lru_cache
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config.settings import azure_client, gpt_deployment

logger = logging.getLogger(__name__)


@dataclass
class QueryAnalysis:
    """Enhanced query analysis result"""
    query_type: str
    skills: List[str]
    location: Optional[str]
    confidence: float
    skill_categories: Dict[str, List[str]]
    query_intent: str
    technical_level: str


class QueryIntent:
    """Query intent classifications"""
    JOB_SEARCH = "job_search"
    SKILL_INQUIRY = "skill_inquiry"
    CAREER_GUIDANCE = "career_guidance"
    GENERAL_CHAT = "general_chat"


class TechnicalLevel:
    """Technical level classifications"""
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    SENIOR = "senior"
    EXPERT = "expert"


class EnhancedQueryService:
    """Enhanced query classification service with rule-based fallbacks"""
    
    def __init__(self):
        # Skill categories for better classification
        self.skill_categories = {
            'programming_languages': [
                'python', 'java', 'javascript', 'typescript', 'c++', 'c#', 'go', 'rust',
                'php', 'ruby', 'swift', 'kotlin', 'scala', 'r', 'matlab', 'perl'
            ],
            'web_technologies': [
                'react', 'angular', 'vue', 'nodejs', 'express', 'django', 'flask',
                'spring', 'laravel', 'rails', 'html', 'css', 'bootstrap', 'jquery'
            ],
            'databases': [
                'mysql', 'postgresql', 'mongodb', 'redis', 'elasticsearch', 'sqlite',
                'oracle', 'cassandra', 'dynamodb', 'neo4j', 'influxdb'
            ],
            'cloud_devops': [
                'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'jenkins', 'gitlab',
                'terraform', 'ansible', 'chef', 'puppet', 'prometheus', 'grafana'
            ],
            'data_science': [
                'machine learning', 'deep learning', 'tensorflow', 'pytorch', 'pandas',
                'numpy', 'scikit-learn', 'data analysis', 'statistics', 'tableau', 'powerbi'
            ],
            'mobile_development': [
                'android', 'ios', 'react native', 'flutter', 'xamarin', 'cordova'
            ],
            'soft_skills': [
                'leadership', 'communication', 'teamwork', 'project management',
                'problem solving', 'analytical thinking', 'creativity'
            ]
        }
        
        # Technical level indicators
        self.level_indicators = {
            TechnicalLevel.BEGINNER: [
                'fresher', 'entry level', 'junior', 'trainee', 'intern', 'graduate',
                'new to', 'learning', 'basic'
            ],
            TechnicalLevel.INTERMEDIATE: [
                'intermediate', 'mid level', 'experienced', '2-4 years', '3-5 years',
                'associate', 'analyst'
            ],
            TechnicalLevel.SENIOR: [
                'senior', 'lead', 'principal', 'architect', '5+ years', 'expert',
                'specialist', 'consultant'
            ],
            TechnicalLevel.EXPERT: [
                'expert', 'guru', 'evangelist', 'director', 'head of', 'chief',
                'vp', 'distinguished', '10+ years'
            ]
        }
        
        # Build reverse skill mapping for fast lookup
        self.skill_to_category = {}
        for category, skills in self.skill_categories.items():
            for skill in skills:
                self.skill_to_category[skill.lower()] = category

    @lru_cache(maxsize=256)
    async def analyze_query(self, user_query: str) -> QueryAnalysis:
        """Enhanced query analysis with rule-based fallback"""
        
        # First try rule-based classification (faster)
        rule_based_result = self._rule_based_analysis(user_query)
        
        # If confidence is high enough, use rule-based result
        if rule_based_result.confidence >= 0.8:
            logger.info(f"Using rule-based classification (confidence: {rule_based_result.confidence})")
            return rule_based_result
        
        # Otherwise, enhance with LLM
        try:
            llm_result = await self._llm_enhanced_analysis(user_query, rule_based_result)
            logger.info(f"Using LLM-enhanced classification (confidence: {llm_result.confidence})")
            return llm_result
        except Exception as e:
            logger.warning(f"LLM analysis failed, falling back to rule-based: {e}")
            return rule_based_result

    def _rule_based_analysis(self, query: str) -> QueryAnalysis:
        """Rule-based query analysis for fast processing"""
        query_lower = query.lower()
        
        # Extract skills
        extracted_skills = self._extract_skills_rule_based(query_lower)
        
        # Extract location
        location = self._extract_location_rule_based(query_lower)
        
        # Determine query type
        if extracted_skills and location:
            query_type = "skill_location"
            confidence = 0.85
        elif extracted_skills:
            query_type = "skill_only"
            confidence = 0.9
        elif location:
            query_type = "location_only"
            confidence = 0.8
        else:
            query_type = "general"
            confidence = 0.7
        
        # Categorize skills
        skill_categories = self._categorize_skills(extracted_skills)
        
        # Determine intent
        query_intent = self._determine_intent(query_lower, extracted_skills)
        
        # Determine technical level
        technical_level = self._determine_technical_level(query_lower)
        
        return QueryAnalysis(
            query_type=query_type,
            skills=extracted_skills,
            location=location,
            confidence=confidence,
            skill_categories=skill_categories,
            query_intent=query_intent,
            technical_level=technical_level
        )

    def _extract_skills_rule_based(self, query: str) -> List[str]:
        """Extract skills using rule-based approach"""
        extracted_skills = []
        
        # Check all known skills
        all_skills = []
        for category_skills in self.skill_categories.values():
            all_skills.extend(category_skills)
        
        for skill in all_skills:
            skill_lower = skill.lower()
            # Check for exact matches and partial matches
            if (skill_lower in query or 
                any(word in query for word in skill_lower.split()) or
                self._fuzzy_skill_match(skill_lower, query)):
                extracted_skills.append(skill)
        
        # Remove duplicates while preserving order
        seen = set()
        unique_skills = []
        for skill in extracted_skills:
            if skill.lower() not in seen:
                seen.add(skill.lower())
                unique_skills.append(skill)
        
        return unique_skills

    def _fuzzy_skill_match(self, skill: str, query: str) -> bool:
        """Enhanced fuzzy matching using edit distance and similarity"""
        from difflib import SequenceMatcher
        import Levenshtein
        
        skill_lower = skill.lower()
        query_lower = query.lower()
        
        # Check if skill appears in query with some variations
        query_words = query_lower.split()
        
        for word in query_words:
            if len(word) >= 3:  # Only check words of reasonable length
                # Calculate similarity using multiple methods
                sequence_ratio = SequenceMatcher(None, skill_lower, word).ratio()
                
                # Levenshtein ratio (normalized edit distance)
                max_len = max(len(skill_lower), len(word))
                if max_len > 0:
                    levenshtein_ratio = 1 - (Levenshtein.distance(skill_lower, word) / max_len)
                else:
                    levenshtein_ratio = 0
                
                # Use the higher similarity
                similarity = max(sequence_ratio, levenshtein_ratio)
                
                # Consider it a match if similarity is high enough
                if similarity >= 0.8:  # 80% similarity threshold
                    return True
                
                # Also check if one word contains the other (for partial matches)
                if (len(skill_lower) >= 4 and skill_lower in word) or (len(word) >= 4 and word in skill_lower):
                    return True
        
        return False

    def _extract_location_rule_based(self, query: str) -> Optional[str]:
        """Extract location using rule-based approach"""
        # Indian cities and states
        locations = [
            'mumbai', 'delhi', 'bangalore', 'bengaluru', 'hyderabad', 'chennai',
            'pune', 'kolkata', 'ahmedabad', 'jaipur', 'surat', 'lucknow',
            'kanpur', 'nagpur', 'indore', 'thane', 'bhopal', 'visakhapatnam',
            'pimpri', 'patna', 'vadodara', 'ghaziabad', 'ludhiana', 'agra',
            'nashik', 'faridabad', 'meerut', 'rajkot', 'kalyan', 'vasai',
            'varanasi', 'srinagar', 'aurangabad', 'dhanbad', 'amritsar',
            'navi mumbai', 'allahabad', 'ranchi', 'haora', 'coimbatore',
            'jabalpur', 'gwalior', 'vijayawada', 'jodhpur', 'madurai',
            'raipur', 'kota', 'guwahati', 'chandigarh', 'solapur',
            # States
            'maharashtra', 'karnataka', 'tamil nadu', 'gujarat', 'rajasthan',
            'uttar pradesh', 'madhya pradesh', 'west bengal', 'bihar',
            'andhra pradesh', 'telangana', 'kerala', 'punjab', 'haryana',
            'jharkhand', 'assam', 'odisha', 'chhattisgarh', 'himachal pradesh',
            'uttarakhand', 'goa', 'tripura', 'meghalaya', 'manipur',
            'nagaland', 'arunachal pradesh', 'mizoram', 'sikkim'
        ]
        
        for location in locations:
            if location in query:
                return location.title()
        
        return None

    def _categorize_skills(self, skills: List[str]) -> Dict[str, List[str]]:
        """Categorize extracted skills"""
        categorized = {}
        
        for skill in skills:
            skill_lower = skill.lower()
            category = self.skill_to_category.get(skill_lower, 'other')
            
            if category not in categorized:
                categorized[category] = []
            categorized[category].append(skill)
        
        return categorized

    def _determine_intent(self, query: str, skills: List[str]) -> str:
        """Determine query intent"""
        job_search_keywords = [
            'job', 'vacancy', 'opening', 'position', 'career', 'work',
            'employment', 'hire', 'recruit', 'opportunity'
        ]
        
        career_guidance_keywords = [
            'advice', 'guidance', 'suggestion', 'recommend', 'should i',
            'career path', 'transition', 'switch', 'learn', 'skill development'
        ]
        
        skill_inquiry_keywords = [
            'what is', 'how to', 'explain', 'difference', 'compare',
            'requirements', 'skills needed', 'prerequisite'
        ]
        
        if any(keyword in query for keyword in job_search_keywords) or skills:
            return QueryIntent.JOB_SEARCH
        elif any(keyword in query for keyword in career_guidance_keywords):
            return QueryIntent.CAREER_GUIDANCE
        elif any(keyword in query for keyword in skill_inquiry_keywords):
            return QueryIntent.SKILL_INQUIRY
        else:
            return QueryIntent.GENERAL_CHAT

    def _determine_technical_level(self, query: str) -> str:
        """Determine technical level from query"""
        for level, indicators in self.level_indicators.items():
            if any(indicator in query for indicator in indicators):
                return level
        
        return TechnicalLevel.INTERMEDIATE  # Default

    async def _llm_enhanced_analysis(self, query: str, rule_result: QueryAnalysis) -> QueryAnalysis:
        """Enhance analysis using LLM for complex queries"""
        
        prompt = f"""
You are an expert job search query analyzer. Enhance the analysis of this user query.

User Query: "{query}"

Current Rule-based Analysis:
- Skills found: {rule_result.skills}
- Location: {rule_result.location}
- Query type: {rule_result.query_type}
- Intent: {rule_result.query_intent}

Your task: Refine and enhance this analysis. Extract any missing skills, improve location detection, and provide accurate confidence score.

Return ONLY valid JSON in this format:
{{
  "query_type": "skill_only" | "location_only" | "skill_location" | "general",
  "skills": ["skill1", "skill2"],
  "location": "location_name" or null,
  "confidence": 0.95,
  "additional_skills": ["any skills missed by rules"],
  "refined_intent": "job_search" | "skill_inquiry" | "career_guidance" | "general_chat"
}}
"""

        try:
            response = azure_client.chat.completions.create(
                model=gpt_deployment,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a job search query analyzer. Return ONLY valid JSON."
                    },
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=500
            )

            content = response.choices[0].message.content.strip()
            
            # Clean response
            content = re.sub(r'```json\s*', '', content)
            content = re.sub(r'\s*```', '', content)
            content = content.strip()

            llm_data = json.loads(content)
            
            # Merge LLM results with rule-based results
            enhanced_skills = list(set(rule_result.skills + llm_data.get('additional_skills', [])))
            
            return QueryAnalysis(
                query_type=llm_data.get('query_type', rule_result.query_type),
                skills=enhanced_skills,
                location=llm_data.get('location') or rule_result.location,
                confidence=min(llm_data.get('confidence', 0.8), 0.98),
                skill_categories=self._categorize_skills(enhanced_skills),
                query_intent=llm_data.get('refined_intent', rule_result.query_intent),
                technical_level=rule_result.technical_level
            )
            
        except Exception as e:
            logger.error(f"LLM enhancement failed: {e}")
            # Return rule-based result with slightly lower confidence
            rule_result.confidence = max(rule_result.confidence - 0.1, 0.5)
            return rule_result

    @lru_cache(maxsize=512)
    def get_skill_suggestions(self, partial_skill: str) -> List[str]:
        """Get skill suggestions for autocomplete"""
        partial_lower = partial_skill.lower()
        suggestions = []
        
        all_skills = []
        for category_skills in self.skill_categories.values():
            all_skills.extend(category_skills)
        
        # Exact prefix matches first
        for skill in all_skills:
            if skill.lower().startswith(partial_lower):
                suggestions.append(skill)
        
        # Partial matches second
        for skill in all_skills:
            if partial_lower in skill.lower() and skill not in suggestions:
                suggestions.append(skill)
        
        return suggestions[:10]  # Limit suggestions

    def get_related_skills(self, skills: List[str]) -> List[str]:
        """Get related skills based on categories"""
        if not skills:
            return []
        
        related = []
        skill_categories_found = set()
        
        # Find categories of input skills
        for skill in skills:
            category = self.skill_to_category.get(skill.lower())
            if category:
                skill_categories_found.add(category)
        
        # Get related skills from same categories
        for category in skill_categories_found:
            for skill in self.skill_categories[category]:
                if skill not in [s.lower() for s in skills]:
                    related.append(skill)
        
        return related[:15]  # Limit related skills