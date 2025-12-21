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
from services.production_search_service import ProductionSearchService
from db.job_repository import get_complete_job_details
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

router = APIRouter()

# Initialize services (will be injected from main app)
embedding_service: LocalEmbeddingService = None
vector_store: FAISSVectorStore = None
gpt_service: GPTService = None
production_search_service: ProductionSearchService = None


def init_services(embed_svc: LocalEmbeddingService, vec_store: FAISSVectorStore, gpt_svc: GPTService, prod_search_svc=None):
    """Initialize services from main app"""
    global embedding_service, vector_store, gpt_service, production_search_service
    embedding_service = embed_svc
    vector_store = vec_store
    gpt_service = gpt_svc
    
    # Use passed production service or create new one
    if prod_search_svc:
        production_search_service = prod_search_svc
    else:
        production_search_service = ProductionSearchService(embed_svc)





@router.post("/search_jobs_production", response_model=JobSearchResponse)
async def search_jobs_production(request: JobSearchRequest) -> JobSearchResponse:
    """
    Production-level job search with hybrid search, ML training, and cross-encoder reranking
    """
    try:
        logger.info(f"Production job search request: {len(request.skills)} skills, limit: {request.limit}")
        
        # Ensure production service is initialized
        if not production_search_service.is_initialized:
            logger.info("Initializing production search service...")
            await production_search_service.initialize()
        
        # Use GPT to expand skills into optimized search text
        query = await gpt_service.expand_skills_text(request.skills)
        
        # Perform production search
        search_results = await production_search_service.search_jobs(
            query=query,
            skills=request.skills,
            top_k=request.limit
        )
        
        # Debug: Log the structure of search_results
        logger.info(f"Search results type: {type(search_results)}")
        logger.info(f"Search results keys: {list(search_results.keys()) if isinstance(search_results, dict) else 'Not a dict'}")
        
        # Check if search_results is a dictionary
        if not isinstance(search_results, dict):
            logger.error(f"Expected dict, got {type(search_results)}: {search_results}")
            return JobSearchResponse(
                jobs=[],
                query_skills=request.skills,
                total_found=0,
                processing_time_ms=0
            )
        
        # Transform production results to match JobSearchResponse format
        job_results = []
        results_list = search_results.get('results', [])
        
        # Debug: Log the results structure
        logger.info(f"Results list type: {type(results_list)}, length: {len(results_list) if isinstance(results_list, list) else 'Not a list'}")
        
        for i, result in enumerate(results_list):
            try:
                # Debug: Log each result structure
                if i == 0:  # Only log first result to avoid spam
                    logger.info(f"First result type: {type(result)}")
                    logger.info(f"First result keys: {list(result.keys()) if isinstance(result, dict) else 'Not a dict'}")
                
                # Check if result is a dictionary
                if not isinstance(result, dict):
                    logger.warning(f"Result {i} is not a dict: {type(result)} - {result}")
                    continue
                
                job_result = JobResult(
                    ncspjobid=str(result.get('job_id', '')),
                    title=result.get('title', ''),
                    match_percentage=float(result.get('relevance_score', 0)) * 100,  # Convert to percentage
                    similarity_score=result.get('similarity_score'),
                    keywords=result.get('keywords'),
                    description=result.get('description'),
                    date=result.get('posted_date'),
                    organizationid=result.get('organization_id'),
                    organization_name=result.get('organization_name'),
                    numberofopenings=result.get('openings_count'),
                    industryname=result.get('industry'),
                    sectorname=result.get('sector'),
                    functionalareaname=result.get('functional_area'),
                    functionalrolename=result.get('functional_role'),
                    aveexp=result.get('experience', {}).get('avg') if isinstance(result.get('experience'), dict) else None,
                    avewage=result.get('salary', {}).get('avg') if isinstance(result.get('salary'), dict) else None,
                    gendercode=result.get('gender_preference'),
                    highestqualification=result.get('qualification'),
                    statename=result.get('location', {}).get('state') if isinstance(result.get('location'), dict) else None,
                    districtname=result.get('location', {}).get('district') if isinstance(result.get('location'), dict) else None,
                    keywords_matched=result.get('matched_skills'),
                    user_skills_matched=result.get('matched_skills')
                )
                job_results.append(job_result)
                
            except Exception as e:
                logger.error(f"Error processing result {i}: {e}")
                continue
        
        logger.info(f"Production search completed: {search_results['total_found']} results in {search_results['processing_time_ms']}ms")
        
        return JobSearchResponse(
            jobs=job_results,
            query_skills=request.skills,
            total_found=search_results.get('total_found', len(job_results)),
            processing_time_ms=search_results.get('processing_time_ms', 0)
        )
        
    except Exception as e:
        logger.error(f"Production job search failed: {e}")
        raise HTTPException(status_code=500, detail=f"Production search failed: {str(e)}")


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


@router.post("/consume_api", response_model=ConsumeAPIResponse)
async def consume_api_endpoint(request: ConsumeAPIRequest):
    """
    Endpoint to consume NCS Vacancy API and store job data in database.

    Flow:
    1. Authenticate with NCS login endpoint to get token
    2. Use token to fetch vacancy data from NCS API
    3. Store the job data in database
    """
    import httpx

    # NCS API URLs (Dev Environment)
    LOGIN_URL =   os.getenv('EXT_API_LOGIN_URL',"https://stagingncsapi.ncs.gov.in/api/login")
    VACANCY_DATA_URL = os.getenv('EXT_API_DATA_URL',"https://stagingncsapi.ncs.gov.in/api/NCS/v1/NCSVacancyDataAPI/Data")

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            # Step 1: Authenticate and get token
            logger.info("Authenticating with NCS API...")
            login_payload = {
                "Username": request.username,
                "Password": request.password
            }

            login_response = await client.post(LOGIN_URL, json=login_payload)
            login_response.raise_for_status()

            login_data = login_response.json()
            token = login_data.get("token")

            if not token:
                raise HTTPException(
                    status_code=401,
                    detail="Authentication failed: No token received from NCS API"
                )

            logger.info("Successfully authenticated with NCS API")

            # Step 2: Fetch vacancy data using the token
            logger.info("Fetching vacancy data from NCS API...")
            headers = {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json"
            }

            vacancy_payload = {
                "UserName": request.username,
                "OptionID": 1,
                "FromDate": request.from_date,
                "ToDate": request.to_date,
                "StateID": request.state_id,
                "DistrictID": request.district_id,
                "JobTitle": request.job_title,
                "Keywords": request.keywords,
                "Gender": request.gender,
                "HighestEducation": request.highest_education,
                "Age": request.age,
                "PageNumber": request.page_number,
                "PageSize": request.page_size
            }

            vacancy_response = await client.post(
                VACANCY_DATA_URL,
                json=vacancy_payload,
                headers=headers
            )
            vacancy_response.raise_for_status()

            # Parse JSON response
            job_data_list = vacancy_response.json()

            if not isinstance(job_data_list, list):
                raise HTTPException(
                    status_code=400,
                    detail="API response should be a list of job objects"
                )

            logger.info(f"Received {len(job_data_list)} jobs from NCS API")

        # Step 3: Store data in database
        jobs_processed = 0

        async with DatabasePool.acquire() as conn:
            for job_item in job_data_list:
                try:
                    # Validate job data structure
                    job_data = JobData(**job_item)

                    # Insert into database with new schema
                    insert_query = """
                    INSERT INTO ncs_job_data
                    (job_id, employer_name, job_title, minimum_experience, maximum_experience,
                     average_experience, job_start_date, job_expiry_date, maximum_wages, minimum_wages,
                     average_wage, number_of_openings, employment_type, industry_id, industry_name,
                     sector_id, sector_name, qualification, wage_type_desc, state_name, district_name,
                     functional_area_name, functional_role_name, job_description, vacancy_url,
                     posted_date, skills, employer_mobile, employer_email, person_name, created_at)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17, $18, $19, $20, $21, $22, $23, $24, $25, $26, $27, $28, $29, $30, NOW())
                    ON CONFLICT (job_id) DO UPDATE SET
                        employer_name = EXCLUDED.employer_name,
                        job_title = EXCLUDED.job_title,
                        minimum_experience = EXCLUDED.minimum_experience,
                        maximum_experience = EXCLUDED.maximum_experience,
                        average_experience = EXCLUDED.average_experience,
                        job_start_date = EXCLUDED.job_start_date,
                        job_expiry_date = EXCLUDED.job_expiry_date,
                        maximum_wages = EXCLUDED.maximum_wages,
                        minimum_wages = EXCLUDED.minimum_wages,
                        average_wage = EXCLUDED.average_wage,
                        number_of_openings = EXCLUDED.number_of_openings,
                        employment_type = EXCLUDED.employment_type,
                        industry_id = EXCLUDED.industry_id,
                        industry_name = EXCLUDED.industry_name,
                        sector_id = EXCLUDED.sector_id,
                        sector_name = EXCLUDED.sector_name,
                        qualification = EXCLUDED.qualification,
                        wage_type_desc = EXCLUDED.wage_type_desc,
                        state_name = EXCLUDED.state_name,
                        district_name = EXCLUDED.district_name,
                        functional_area_name = EXCLUDED.functional_area_name,
                        functional_role_name = EXCLUDED.functional_role_name,
                        job_description = EXCLUDED.job_description,
                        vacancy_url = EXCLUDED.vacancy_url,
                        posted_date = EXCLUDED.posted_date,
                        skills = EXCLUDED.skills,
                        employer_mobile = EXCLUDED.employer_mobile,
                        employer_email = EXCLUDED.employer_email,
                        person_name = EXCLUDED.person_name,
                        updated_at = NOW()
                    """

                    await conn.execute(
                        insert_query,
                        job_data.JobID,
                        job_data.EmployerName,
                        job_data.JobTitle,
                        job_data.MinimumExperience,
                        job_data.MaximunExperience,
                        job_data.AverageExp,
                        job_data.JobStartDate,
                        job_data.JobExpiryDate,
                        job_data.MaximunWages,
                        job_data.MinimumWages,
                        job_data.AverageWage,
                        job_data.NumberofOpenings,
                        job_data.EmploymentType,
                        job_data.IndustryID,
                        job_data.IndustryName,
                        job_data.SectorId,
                        job_data.SectorName,
                        job_data.Qualification,
                        job_data.WageTypeDesc,
                        job_data.StateName,
                        job_data.DistrictName,
                        job_data.FunctionalAreaName,
                        job_data.FunctionalRoleName,
                        job_data.JobDescription,
                        job_data.VacancyURL,
                        job_data.PostedDate,
                        job_data.Skills,
                        job_data.EmployerMobile,
                        job_data.EmployerEmail,
                        job_data.PersonName
                    )

                    jobs_processed += 1

                except Exception as e:
                    logger.error(f"Error processing job item {job_item.get('JobID', 'unknown')}: {e}")
                    continue

        logger.info(f"Successfully processed {jobs_processed} jobs from NCS API")

        return ConsumeAPIResponse(
            message=f"Successfully processed {jobs_processed} jobs from NCS API",
            jobs_processed=jobs_processed,
            success=True
        )

    except httpx.HTTPStatusError as e:
        logger.error(f"HTTP error when calling NCS API: {e.response.status_code} - {e.response.text}")
        raise HTTPException(
            status_code=e.response.status_code,
            detail=f"NCS API error: {e.response.text}"
        )
    except httpx.HTTPError as e:
        logger.error(f"HTTP error when calling NCS API: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to fetch data from NCS API: {str(e)}")
    except Exception as e:
        logger.error(f"Error in consume_api_endpoint: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.post("/consume_api_test", response_model=ConsumeAPIResponse)
async def consume_api_test_endpoint():
    """
    Test endpoint to consume sample NCS job data and store in database.
    Uses sample data matching the new NCS API response format for testing.
    """
    try:
        # Sample job data matching the new NCS API response format
        job_data_list = [
            {
                "JobID": 5427169,
                "EmployerName": "blinkit",
                "JobTitle": "Grocery Delivery Executive",
                "MinimumExperience": 0,
                "MaximunExperience": 372,
                "AverageExp": 186,
                "JobStartDate": "2025-03-24T23:53:43",
                "JobExpiryDate": "2025-04-07T23:59:59",
                "MaximunWages": 50000,
                "MinimumWages": 40000,
                "AverageWage": 45000,
                "NumberofOpenings": 1,
                "EmploymentType": "Full Time",
                "IndustryID": 14,
                "IndustryName": "Specialized Professional Services",
                "SectorId": 10,
                "SectorName": "Company",
                "Qualification": None,
                "WageTypeDesc": "Monthly",
                "StateName": "Haryana",
                "DistrictName": "Gurugram",
                "FunctionalAreaName": "Others",
                "FunctionalRoleName": "Others",
                "JobDescription": "Hey there! Looking for a flexible and rewarding opportunity? Join our team as a Grocery Delivery Executive at Blinkit. You will be responsible for delivering groceries to customers in a timely manner.",
                "VacancyURL": "https://www.ncs.gov.in/job-seeker/Pages/ViewJobDetails.aspx?JSID=IwTJw8ew3sE%3D&RowID=IwTJw8ew3sE%3D",
                "PostedDate": "2025-03-24T00:00:00",
                "Skills": "delivery",
                "EmployerMobile": "",
                "EmployerEmail": "",
                "PersonName": "roshita silwani"
            },
            {
                "JobID": 5427170,
                "EmployerName": "MUTHOOT FINANCE LTD",
                "JobTitle": "Branch Sales Executive",
                "MinimumExperience": 0,
                "MaximunExperience": 60,
                "AverageExp": 30,
                "JobStartDate": "2025-03-25T10:00:00",
                "JobExpiryDate": "2025-04-25T23:59:59",
                "MaximunWages": 25000,
                "MinimumWages": 15000,
                "AverageWage": 20000,
                "NumberofOpenings": 700,
                "EmploymentType": "Full Time",
                "IndustryID": 8,
                "IndustryName": "Finance and Insurance",
                "SectorId": 10,
                "SectorName": "Company",
                "Qualification": "Graduate",
                "WageTypeDesc": "Monthly",
                "StateName": "Telangana",
                "DistrictName": "Hyderabad",
                "FunctionalAreaName": "Marketing & Sales",
                "FunctionalRoleName": "Sales Executive",
                "JobDescription": "Key Responsibilities: Assist in daily branch Gold loan operations and customer service. Support branch team in handling customer queries and resolving issues. Participate in lead generation, client acquisition, and retention activities.",
                "VacancyURL": "https://www.ncs.gov.in/job-seeker/Pages/ViewJobDetails.aspx?JSID=test123",
                "PostedDate": "2025-03-25T00:00:00",
                "Skills": "acquisition,Marketing,Retention,customer service",
                "EmployerMobile": "",
                "EmployerEmail": "hr@muthootfinance.com",
                "PersonName": "HR Team"
            }
        ]

        # Store data in database
        jobs_processed = 0

        async with DatabasePool.acquire() as conn:
            for job_item in job_data_list:
                try:
                    # Validate job data structure
                    job_data = JobData(**job_item)

                    # Insert into database with new schema
                    insert_query = """
                    INSERT INTO ncs_job_data
                    (job_id, employer_name, job_title, minimum_experience, maximum_experience,
                     average_experience, job_start_date, job_expiry_date, maximum_wages, minimum_wages,
                     average_wage, number_of_openings, employment_type, industry_id, industry_name,
                     sector_id, sector_name, qualification, wage_type_desc, state_name, district_name,
                     functional_area_name, functional_role_name, job_description, vacancy_url,
                     posted_date, skills, employer_mobile, employer_email, person_name, created_at)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17, $18, $19, $20, $21, $22, $23, $24, $25, $26, $27, $28, $29, $30, NOW())
                    ON CONFLICT (job_id) DO UPDATE SET
                        employer_name = EXCLUDED.employer_name,
                        job_title = EXCLUDED.job_title,
                        minimum_experience = EXCLUDED.minimum_experience,
                        maximum_experience = EXCLUDED.maximum_experience,
                        average_experience = EXCLUDED.average_experience,
                        job_start_date = EXCLUDED.job_start_date,
                        job_expiry_date = EXCLUDED.job_expiry_date,
                        maximum_wages = EXCLUDED.maximum_wages,
                        minimum_wages = EXCLUDED.minimum_wages,
                        average_wage = EXCLUDED.average_wage,
                        number_of_openings = EXCLUDED.number_of_openings,
                        employment_type = EXCLUDED.employment_type,
                        industry_id = EXCLUDED.industry_id,
                        industry_name = EXCLUDED.industry_name,
                        sector_id = EXCLUDED.sector_id,
                        sector_name = EXCLUDED.sector_name,
                        qualification = EXCLUDED.qualification,
                        wage_type_desc = EXCLUDED.wage_type_desc,
                        state_name = EXCLUDED.state_name,
                        district_name = EXCLUDED.district_name,
                        functional_area_name = EXCLUDED.functional_area_name,
                        functional_role_name = EXCLUDED.functional_role_name,
                        job_description = EXCLUDED.job_description,
                        vacancy_url = EXCLUDED.vacancy_url,
                        posted_date = EXCLUDED.posted_date,
                        skills = EXCLUDED.skills,
                        employer_mobile = EXCLUDED.employer_mobile,
                        employer_email = EXCLUDED.employer_email,
                        person_name = EXCLUDED.person_name,
                        updated_at = NOW()
                    """

                    await conn.execute(
                        insert_query,
                        job_data.JobID,
                        job_data.EmployerName,
                        job_data.JobTitle,
                        job_data.MinimumExperience,
                        job_data.MaximunExperience,
                        job_data.AverageExp,
                        job_data.JobStartDate,
                        job_data.JobExpiryDate,
                        job_data.MaximunWages,
                        job_data.MinimumWages,
                        job_data.AverageWage,
                        job_data.NumberofOpenings,
                        job_data.EmploymentType,
                        job_data.IndustryID,
                        job_data.IndustryName,
                        job_data.SectorId,
                        job_data.SectorName,
                        job_data.Qualification,
                        job_data.WageTypeDesc,
                        job_data.StateName,
                        job_data.DistrictName,
                        job_data.FunctionalAreaName,
                        job_data.FunctionalRoleName,
                        job_data.JobDescription,
                        job_data.VacancyURL,
                        job_data.PostedDate,
                        job_data.Skills,
                        job_data.EmployerMobile,
                        job_data.EmployerEmail,
                        job_data.PersonName
                    )

                    jobs_processed += 1

                except Exception as e:
                    logger.error(f"Error processing job item {job_item.get('JobID', 'unknown')}: {e}")
                    continue

        return ConsumeAPIResponse(
            message=f"Successfully processed {jobs_processed} test jobs",
            jobs_processed=jobs_processed,
            success=True
        )

    except Exception as e:
        logger.error(f"Error in consume_api_test_endpoint: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


# Production system management endpoints

@router.get("/search_suggestions")
async def get_search_suggestions(q: str):
    """Get search suggestions from database sector_master table keywords"""
    try:
        from services.database_suggestion_service import DatabaseSuggestionService
        
        logger.info(f"Search suggestions - Query: '{q}'")
        
        if len(q.strip()) < 2:
            # For very short queries or empty queries, return no suggestions
            return {
                "suggestions": [],
                "source": "empty_query",
                "query": q,
                "total_found": 0
            }
        
        # Search matching keywords without any exclusions
        result = await DatabaseSuggestionService.search_skills_advanced(
            query=q,
            excluded_skills=[],  # No exclusions - always search everything
            limit=10
        )
        
        # Format response to match frontend expectations
        simple_suggestions = [item['skill'] for item in result.get('suggestions', [])]
        
        return {
            "suggestions": simple_suggestions,
            "source": "database_search", 
            "query": q,
            "total_found": result.get('total_found', 0)
        }
        
    except Exception as e:
        logger.error(f"Failed to get database search suggestions: {e}")
        return {"suggestions": [], "error": str(e), "source": "error"}


@router.get("/service_status")
async def get_service_status():
    """Get status of all production services including optimization stats"""
    try:
        base_status = {"status": "not_initialized", "services": {}}
        
        if production_search_service:
            base_status = await production_search_service.get_service_status()
        
        # Add optimization stats from vector store
        if vector_store:
            try:
                optimization_stats = await vector_store.get_optimization_stats()
                base_status["optimization"] = {
                    "faiss_index_loaded": optimization_stats.get("is_loaded", False),
                    "total_jobs_indexed": optimization_stats.get("faiss_index_size", 0),
                    "embedding_dimension": optimization_stats.get("dimension", "unknown"),
                    "cache_stats": optimization_stats.get("embedding_cache_stats", {})
                }
                
                # Check if optimization is active
                has_optimized_service = hasattr(vector_store, 'optimized_embedding_service')
                base_status["optimization"]["optimized_pipeline_active"] = has_optimized_service
                
            except Exception as opt_e:
                logger.warning(f"Could not get optimization stats: {opt_e}")
                base_status["optimization"] = {"status": "error", "error": str(opt_e)}
        
        return base_status
        
    except Exception as e:
        logger.error(f"Failed to get service status: {e}")
        return {"status": "error", "error": str(e)}


@router.post("/initialize_production")
async def initialize_production_system(force_retrain: bool = False):
    """Initialize or reinitialize the production search system with optimized pipeline"""
    try:
        initialization_results = {}
        start_time = asyncio.get_event_loop().time()
        
        # Initialize production search service if available
        if production_search_service:
            logger.info(f"Initializing production system (force_retrain={force_retrain})...")
            await production_search_service.initialize(force_retrain)
            initialization_results["production_service"] = "initialized"
        
        # Initialize/rebuild optimized vector store
        if vector_store:
            logger.info("Initializing optimized vector store...")
            vector_start = asyncio.get_event_loop().time()
            
            await vector_store.load_jobs_from_db(force_reload=force_retrain)
            
            vector_time = asyncio.get_event_loop().time() - vector_start
            optimization_stats = await vector_store.get_optimization_stats()
            
            initialization_results["vector_store"] = {
                "status": "ready",
                "rebuild_time_seconds": vector_time,
                "total_jobs_indexed": optimization_stats.get("faiss_index_size", 0),
                "cache_stats": optimization_stats.get("embedding_cache_stats", {})
            }
        
        total_time = asyncio.get_event_loop().time() - start_time
        
        return {
            "message": "Production system with optimization initialized successfully",
            "force_retrain": force_retrain,
            "status": "ready",
            "initialization_time_seconds": total_time,
            "components": initialization_results
        }
        
    except Exception as e:
        logger.error(f"Failed to initialize production system: {e}")
        raise HTTPException(status_code=500, detail=f"Initialization failed: {str(e)}")


@router.post("/retrain_models")
async def retrain_models():
    """Retrain all ML models with latest data"""
    try:
        if not production_search_service:
            raise HTTPException(status_code=503, detail="Production service not available")
        
        logger.info("Starting model retraining...")
        await production_search_service.retrain_models()
        
        return {
            "message": "Models retrained successfully",
            "status": "completed"
        }
        
    except Exception as e:
        logger.error(f"Model retraining failed: {e}")
        raise HTTPException(status_code=500, detail=f"Retraining failed: {str(e)}")


@router.get("/cache_stats")
async def get_cache_statistics():
    """Get cache statistics for monitoring"""
    try:
        from services.cache_manager import get_cache_statistics
        stats = get_cache_statistics()
        return stats
        
    except Exception as e:
        logger.error(f"Failed to get cache stats: {e}")
        return {"error": str(e)}


@router.post("/clear_cache")
async def clear_all_cache():
    """Clear all caches - useful for development"""
    try:
        from services.cache_manager import clear_all_caches
        clear_all_caches()
        
        return {"message": "All caches cleared successfully"}
        
    except Exception as e:
        logger.error(f"Failed to clear caches: {e}")
        raise HTTPException(status_code=500, detail=f"Cache clearing failed: {str(e)}")


@router.get("/optimization_status")
async def get_optimization_status():
    """Get detailed optimization status and performance metrics"""
    try:
        if not vector_store:
            return {"status": "vector_store_not_available"}
        
        # Get optimization statistics
        optimization_stats = await vector_store.get_optimization_stats()
        
        # Check if files exist
        import os
        file_status = {
            "faiss_index_exists": os.path.exists("faiss_job_index.bin"),
            "metadata_exists": os.path.exists("job_metadata.pkl"),
            "cache_exists": os.path.exists("optimized_embeddings_cache.pkl")
        }
        
        # Check database record count
        try:
            from config.database import DB_CONFIG
            import asyncpg
            
            conn = await asyncpg.connect(**DB_CONFIG)
            try:
                db_record_count = await conn.fetchval("""
                    SELECT COUNT(*) 
                    FROM vacancies_summary
                    WHERE (keywords IS NOT NULL AND keywords != '')
                       OR (description IS NOT NULL AND description != '')
                """)
            finally:
                await conn.close()
        except Exception:
            db_record_count = "unknown"
        
        return {
            "optimization_active": hasattr(vector_store, 'optimized_embedding_service'),
            "faiss_status": {
                "loaded": optimization_stats.get("is_loaded", False),
                "indexed_jobs": optimization_stats.get("faiss_index_size", 0),
                "dimension": optimization_stats.get("dimension", "unknown")
            },
            "embedding_cache": optimization_stats.get("embedding_cache_stats", {}),
            "file_status": file_status,
            "database_records": db_record_count,
            "sync_status": "in_sync" if optimization_stats.get("faiss_index_size", 0) == db_record_count else "out_of_sync"
        }
        
    except Exception as e:
        logger.error(f"Failed to get optimization status: {e}")
        return {"status": "error", "error": str(e)}


@router.post("/rebuild_index")
async def rebuild_vector_index(force: bool = False):
    """Rebuild the vector index with optimized pipeline"""
    try:
        if not vector_store:
            raise HTTPException(status_code=503, detail="Vector store not available")
        
        logger.info(f"Starting vector index rebuild (force={force})...")
        start_time = asyncio.get_event_loop().time()
        
        # Check if rebuild is needed
        if not force:
            optimization_stats = await vector_store.get_optimization_stats()
            if optimization_stats.get("is_loaded", False):
                return {
                    "message": "Index already exists. Use force=true to rebuild anyway.",
                    "current_stats": optimization_stats
                }
        
        # Perform rebuild
        await vector_store.load_jobs_from_db(force_reload=True)
        
        # Get final stats
        rebuild_time = asyncio.get_event_loop().time() - start_time
        final_stats = await vector_store.get_optimization_stats()
        
        return {
            "message": "Vector index rebuilt successfully",
            "rebuild_time_seconds": rebuild_time,
            "jobs_indexed": final_stats.get("faiss_index_size", 0),
            "cache_stats": final_stats.get("embedding_cache_stats", {}),
            "throughput_jobs_per_second": final_stats.get("faiss_index_size", 0) / rebuild_time if rebuild_time > 0 else 0
        }
        
    except Exception as e:
        logger.error(f"Failed to rebuild index: {e}")
        raise HTTPException(status_code=500, detail=f"Index rebuild failed: {str(e)}")
