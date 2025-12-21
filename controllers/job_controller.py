import os
import asyncio
import logging

from fastapi import APIRouter, HTTPException

from config.database import DatabasePool
from models.job import (
    JobSearchRequest, JobSearchResponse, JobResult,
    JobData, ConsumeAPIResponse, ConsumeAPIRequest,
    NCSLoginRequest, NCSVacancyDataRequest
)
from services.embedding_service import LocalEmbeddingService
from services.vector_store import FAISSVectorStore
from services.gpt_service import GPTService
from db.job_repository import get_complete_job_details
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

router = APIRouter()

# Initialize services (will be injected from main app)
embedding_service: LocalEmbeddingService = None
vector_store: FAISSVectorStore = None
gpt_service: GPTService = None


def init_services(embed_svc: LocalEmbeddingService, vec_store: FAISSVectorStore, gpt_svc: GPTService):
    """Initialize services from main app"""
    global embedding_service, vector_store, gpt_service
    embedding_service = embed_svc
    vector_store = vec_store
    gpt_service = gpt_svc





@router.post("/search_jobs", response_model=JobSearchResponse)
async def search_jobs(request: JobSearchRequest) -> JobSearchResponse:
    """
    Search for relevant job postings based on skills
    """
    start_time = asyncio.get_event_loop().time()

    try:
        logger.info(f"Job search request: {len(request.skills)} skills, limit: {request.limit}")

        # Combine skills into text for embedding
        skills_text = await gpt_service.expand_skills_text(request.skills)
        print(f"Expanded skills text: {skills_text}")

        # Generate embedding for skills
        skills_embedding = await embedding_service.get_embedding(skills_text)
        logger.info(f"Generated embedding for skills: {skills_text[:100]}...")

        # Search similar jobs using FAISS
        similar_jobs = await vector_store.search_similar_jobs(skills_embedding, top_k=50)

        if not similar_jobs:
            return JobSearchResponse(
                jobs=[],
                query_skills=request.skills,
                total_found=0,
                processing_time_ms=int((asyncio.get_event_loop().time() - start_time) * 1000)
            )

        # Re-rank with Azure GPT
        ranked_jobs = await gpt_service.rerank_jobs(request.skills, similar_jobs)

        ranked_jobs.sort(key=lambda job: job.get("match_percentage", 0), reverse=True)

        job_ids = [job["ncspjobid"] for job in ranked_jobs[:request.limit]]
        complete_jobs = await get_complete_job_details(job_ids)
        # Convert to response format
        job_results = []
        for job_data in ranked_jobs[:request.limit]:
            # Find complete job data from database
            complete_job = next((j for j in complete_jobs if j["ncspjobid"] == job_data["ncspjobid"]), {})

            job_result = JobResult(
                ncspjobid=job_data["ncspjobid"],
                title=job_data["title"],
                match_percentage=job_data["match_percentage"],
                match_reason=job_data.get("match_reason"),
                similarity_score=next((j.get("similarity") for j in similar_jobs if j["ncspjobid"] == job_data["ncspjobid"]), None),
                keywords=complete_job.get("keywords"),
                description=complete_job.get("description"),
                date=complete_job.get("date"),
                organizationid=complete_job.get("organizationid"),
                organization_name=complete_job.get("organization_name"),
                numberofopenings=complete_job.get("numberofopenings"),
                industryname=complete_job.get("industryname"),
                sectorname=complete_job.get("sectorname"),
                functionalareaname=complete_job.get("functionalareaname"),
                functionalrolename=complete_job.get("functionalrolename"),
                aveexp=complete_job.get("aveexp"),
                avewage=complete_job.get("avewage"),
                gendercode=complete_job.get("gendercode"),
                highestqualification=complete_job.get("highestqualification"),
                statename=complete_job.get("statename"),
                districtname=complete_job.get("districtname"),
                keywords_matched=job_data.get("keywords_matched"),
                keywords_unmatched=job_data.get("keywords_unmatched"),
                user_skills_matched=job_data.get("user_skills_matched"),
                keyword_match_score=job_data.get("keyword_matches")
            )
            job_results.append(job_result)

        processing_time_ms = int((asyncio.get_event_loop().time() - start_time) * 1000)

        logger.info(f"Job search completed: {len(job_results)} jobs returned in {processing_time_ms}ms")

        return JobSearchResponse(
            jobs=job_results,
            query_skills=request.skills,
            total_found=len(ranked_jobs),
            processing_time_ms=processing_time_ms
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Job search failed: {e}")
        raise HTTPException(status_code=500, detail="Job search failed")
    

@router.get("/search_suggestions")
async def get_search_suggestions(q: str):
    """Get search suggestions from database sector_master table keywords"""
    try:
        from services.database_suggestion_service import DatabaseSuggestionService
        
        logger.info(f"Search suggestions - Query: '{q}'")
        
        if len(q.strip()) < 2:
            return {
                "suggestions": [],
                "source": "empty_query",
                "query": q,
                "total_found": 0
            }
        
        # Add debugging - check if we can get any data from sector_master
        async with DatabasePool.acquire() as conn:
            # Test basic table access
            table_count = await conn.fetchval("SELECT COUNT(*) FROM sector_master")
            logger.info(f"Total rows in sector_master: {table_count}")
            
            # Check keywords column
            keyword_count = await conn.fetchval("SELECT COUNT(*) FROM sector_master WHERE keywords IS NOT NULL AND keywords != ''")
            logger.info(f"Rows with keywords: {keyword_count}")
            
            # Sample keywords
            sample_keywords = await conn.fetch("SELECT keywords FROM sector_master WHERE keywords IS NOT NULL AND keywords != '' LIMIT 3")
            logger.info(f"Sample keywords: {[row['keywords'] for row in sample_keywords]}")
        
        result = await DatabaseSuggestionService.search_skills_advanced(
            query=q,
            excluded_skills=[],  
            limit=10
        )
        
        logger.info(f"Search result: {result}")
        
        simple_suggestions = [item['skill'] for item in result.get('suggestions', [])]
        
        return {
            "suggestions": simple_suggestions,
            "source": "database_search", 
            "query": q,
            "total_found": result.get('total_found', 0),
            "debug_info": {
                "table_rows": table_count if 'table_count' in locals() else 0,
                "keyword_rows": keyword_count if 'keyword_count' in locals() else 0
            }
        }
        
    except Exception as e:
        logger.error(f"Failed to get database search suggestions: {e}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        return {"suggestions": [], "error": str(e), "source": "error"}

