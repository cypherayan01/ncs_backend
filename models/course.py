import re
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, validator


class CourseRecommendationRequest(BaseModel):
    keywords_unmatched: List[str] = Field(..., min_items=1, max_items=20, description="List of unmatched keywords to get course recommendations for")

    @validator('keywords_unmatched', pre=True)
    def validate_keywords(cls, v):
        if not v:
            raise ValueError('Keywords list cannot be empty')

        # Handle different input types
        if isinstance(v, str):
            v = [s.strip() for s in v.split(',') if s.strip()]

        # Clean keywords
        cleaned_keywords = []
        for keyword in v:
            if isinstance(keyword, str) and keyword.strip():
                cleaned = keyword.strip()
                if len(cleaned) > 1:
                    cleaned_keywords.append(cleaned)

        if not cleaned_keywords:
            raise ValueError('No valid keywords found after cleaning')

        if len(cleaned_keywords) > 20:
            cleaned_keywords = cleaned_keywords[:20]

        return cleaned_keywords


class CourseRecommendationFromJobsRequest(BaseModel):
    user_skills: List[str] = Field(..., min_items=1, max_items=10, description="User's input skills")
    job_results: List[Dict[str, Any]] = Field(..., min_items=1, description="Job search results to extract skills from")

    @validator('user_skills', pre=True)
    def validate_user_skills(cls, v):
        if not v:
            raise ValueError('User skills list cannot be empty')

        # Handle different input types
        if isinstance(v, str):
            v = [s.strip() for s in v.split(',') if s.strip()]

        cleaned_skills = []
        for skill in v:
            if isinstance(skill, str) and skill.strip() and len(skill.strip()) > 1:
                cleaned_skills.append(skill.strip())

        if not cleaned_skills:
            raise ValueError('No valid user skills found')

        return cleaned_skills[:10]  # Limit to 10 skills

    @validator('job_results', pre=True)
    def validate_job_results(cls, v):
        if not v:
            raise ValueError('Job results list cannot be empty')

        if not isinstance(v, list):
            raise ValueError('Job results must be a list')

        # Ensure each job result has minimum required fields
        cleaned_jobs = []
        for job in v:
            if isinstance(job, dict):
                # Ensure required fields exist (with defaults if missing)
                cleaned_job = {
                    'ncspjobid': job.get('ncspjobid', 'unknown'),
                    'title': job.get('title', 'Unknown Title'),
                    'keywords': job.get('keywords', ''),
                    'description': job.get('description', ''),
                    'match_percentage': job.get('match_percentage', 0)
                }
                cleaned_jobs.append(cleaned_job)

        if not cleaned_jobs:
            raise ValueError('No valid job results found')

        return cleaned_jobs


class CourseRecommendation(BaseModel):
    course_name: str
    platform: str
    duration: str
    link: str
    educator: str
    skill_covered: str
    difficulty_level: Optional[str] = None
    rating: Optional[str] = None


class CourseRecommendationResponse(BaseModel):
    recommendations: List[CourseRecommendation]
    keywords_processed: List[str]
    total_recommendations: int
    processing_time_ms: int
