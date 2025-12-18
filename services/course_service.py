import re
import json
import logging
import asyncpg
from typing import List, Dict

from config.settings import azure_client, gpt_deployment
from config.database import DB_CONFIG

logger = logging.getLogger(__name__)


class CourseRecommendationService:
    """Service class for dynamic course recommendations using Azure OpenAI"""

    @staticmethod
    async def get_course_recommendations_from_jobs(job_results: List[Dict], user_skills: List[str]) -> List[Dict]:
        """
        Get course recommendations based on skills extracted from job search results
        
        Process:
        1. Extract all skills/keywords from the job search results
        2. Filter and rank by relevance to user's domain
        3. Select top 4 most relevant skills (excluding user's existing skills)
        4. Use OpenAI to recommend courses for those skills
        """
        if not job_results:
            return []
        
        try:
            # Step 1: Extract relevant skills from job results
            related_skills = await CourseRecommendationService._extract_skills_from_jobs(job_results, user_skills)
            
            if not related_skills:
                logger.warning(f"No relevant skills extracted from job results for: {user_skills}")
                return []
            
            # Step 2: Use OpenAI to get course recommendations for these skills
            courses = await CourseRecommendationService._get_openai_course_recommendations(related_skills)
            
            return courses
            
        except Exception as e:
            logger.error(f"Course recommendation failed: {e}")
            return []

    @staticmethod
    async def get_course_recommendations(user_skills: List[str]) -> List[Dict]:
        """Get course recommendations directly from user skills (without job analysis)"""
        if not user_skills:
            logger.warning("No user skills provided for course recommendations")
            return []
            
        try:
            logger.info(f"Getting course recommendations for skills: {user_skills}")
            
            # Use OpenAI to get course recommendations for these skills directly
            courses = await CourseRecommendationService._get_openai_course_recommendations(user_skills)
            
            return courses
            
        except Exception as e:
            logger.error(f"Course recommendation failed: {e}")
            return []

    @staticmethod
    async def _extract_skills_from_jobs(job_results: List[Dict], user_skills: List[str]) -> List[str]:
        """Extract relevant skills from job search results"""
        
        try:
            all_skills = set()
            user_skills_lower = [skill.lower().strip() for skill in user_skills]
            
            # Extract skills from all job results
            for job in job_results:
                keywords = job.get('keywords', '') or ''
                title = job.get('title', '') or ''
                
                # Process keywords
                if keywords and keywords.strip():
                    INVALID_SKILLS = {
                        'na', 'n/a', 'n.a', 'n.a.', 'na.', 'n/a.',
                        'none', 'null', 'nil',
                        'not applicable', 'not available',
                        'hybrid','apis'
                    }
                    skill_list = [skill.strip() for skill in keywords.split(',') if skill.strip()]
                    
                    for skill in skill_list:
                        skill_clean = skill.strip()
                        skill_lower = skill_clean.lower()
                        
                        # Filter out invalid/empty skills and user's existing skills
                        if (skill_clean and skill!='NA' and skill!='N/A' and skill!='Hybrid' and
                            skill_lower not in INVALID_SKILLS and
                            skill_lower not in user_skills_lower and
                            len(skill_clean) > 1 and
                            not skill_clean.isdigit() and
                            not skill_lower.startswith('no ') and
                            not any(invalid in skill_lower for invalid in ['n/', '/a', 'not app', 'not avail'])):
                            
                            all_skills.add(skill_clean.title())
            
            # Use OpenAI to select the top 4 most relevant skills
            if all_skills:
                relevant_skills = await CourseRecommendationService._select_relevant_skills(
                    list(all_skills), user_skills, target_count=4
                )
                logger.info(f"Selected {len(relevant_skills)} relevant skills from job results: {relevant_skills}")
                return relevant_skills
            else:
                logger.warning("No valid skills extracted from job results")
                return []
                
        except Exception as e:
            logger.error(f"Skill extraction failed: {e}")
            return []

    @staticmethod
    async def _select_relevant_skills(available_skills: List[str], user_skills: List[str], target_count: int = 4) -> List[str]:
        """Use OpenAI to select most relevant skills for the user's domain"""
        
        if len(available_skills) <= target_count:
            return available_skills
        
        available_skills = [
            s for s in available_skills
            if s.strip().lower() not in {'na', 'n/a', 'n.a', 'na.', 'n/a.'}
        ]
        skills_str = ', '.join(available_skills)
        user_skills_str = ', '.join(user_skills)
        
        prompt = f"""
You are a career advisor. A developer with skills: {user_skills_str}

From these skills found in job listings: {skills_str}

Select the TOP {target_count} most relevant and complementary skills for this developer's career growth.

RULES:
1. Select skills that are technically related to their domain
2. Prioritize skills that commonly work together with their existing skills
3. Choose skills that enhance their career prospects
4. Avoid generic business skills, soft skills, or unrelated technical skills

Return ONLY a JSON array of exactly {target_count} skill names:
["skill1", "skill2", "skill3", "skill4"]
"""

        try:
            logger.info(f"Selecting relevant skills using OpenAI from {len(available_skills)} available skills")
            
            response = azure_client.chat.completions.create(
                model=gpt_deployment,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a career advisor. Return ONLY a JSON array of skill names. NO explanation."
                    },
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=200
            )

            content = response.choices[0].message.content.strip()
            
            # Clean response
            content = re.sub(r'```json\s*', '', content)
            content = re.sub(r'```\s*', '', content)
            content = content.strip()

            try:
                selected_skills = json.loads(content)
                if isinstance(selected_skills, list) and len(selected_skills) <= target_count:
                    logger.info(f"OpenAI selected {len(selected_skills)} relevant skills: {selected_skills}")
                    return selected_skills
                else:
                    logger.warning("OpenAI returned invalid skill selection, using fallback")
                    return available_skills[:target_count]

            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse OpenAI skill selection: {e}")
                return available_skills[:target_count]

        except Exception as e:
            logger.error(f"OpenAI skill selection failed: {e}")
            return available_skills[:target_count]

    @staticmethod 
    async def _get_openai_course_recommendations(skills: List[str]) -> List[Dict]:
        """Use OpenAI to generate course recommendations for skills"""
        
        if not skills:
            return []
        
        skills_str = ', '.join(skills)

        prompt = f"""
You are an expert career advisor. Generate course recommendations for these skills: {skills_str}

Provide MAXIMUM 2 total high-quality courses from these platforms ONLY:
- Udemy.com
- Coursera.org  
- edX.org
- Pluralsight.com
- LinkedIn Learning

REQUIREMENTS:
1. Return EXACTLY 2 courses total (not per skill)
2. Use ACTUAL course titles from real platforms
3. Provide realistic course URLs
4. Include real instructor/organization names
5. Focus on quality over quantity
6. Select the most important skills from the list if multiple skills provided

For each course provide:
- course_name: Specific real course title
- platform: One of the approved platforms
- duration: Realistic timeframe
- link: Actual course URL
- educator: Real instructor/organization name
- skill_covered: The exact skill from the list
- difficulty_level: Beginner/Intermediate/Advanced
- rating: Realistic rating like "4.5/5"

Return ONLY a valid JSON array. NO explanatory text. NO markdown formatting.

Example format:
[
  {{
    "course_name": "Complete Java Programming Masterclass",
    "platform": "Udemy",
    "duration": "80 hours", 
    "link": "https://www.udemy.com/course/java-programming-masterclass/",
    "educator": "Tim Buchalka",
    "skill_covered": "Java",
    "difficulty_level": "All Levels",
    "rating": "4.6/5"
  }}
]
"""

        try:
            logger.info(f"Getting OpenAI course recommendations for skills: {skills_str}")

            response = azure_client.chat.completions.create(
                model=gpt_deployment,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a learning advisor. Return ONLY valid JSON array with course recommendations. NO explanation text. NO markdown."
                    },
                    {"role": "user", "content": prompt}
                ],
                temperature=0.2,
                max_tokens=3000
            )

            content = response.choices[0].message.content.strip()

            # Clean response
            content = re.sub(r'```json\s*', '', content)
            content = re.sub(r'```\s*', '', content)
            content = content.strip()

            try:
                courses = json.loads(content)
                if isinstance(courses, list) and len(courses) > 0:
                    logger.info(f"Successfully got {len(courses)} course recommendations from OpenAI")
                    return courses
                else:
                    logger.warning("OpenAI returned empty or invalid course list")
                    return []

            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse OpenAI course response: {e}")
                logger.debug(f"Raw response: {content}")
                return []

        except Exception as e:
            logger.error(f"OpenAI course recommendation failed: {e}")
            return []
