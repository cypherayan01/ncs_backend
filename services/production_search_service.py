import logging
import asyncio
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict

from services.hybrid_search_service import HybridSearchService
from services.enhanced_query_service import EnhancedQueryService
from services.skill_taxonomy_service import SkillTaxonomyService
from services.cross_encoder_service import CrossEncoderService, FallbackRerankingService
from services.dynamic_semantic_service import DynamicSemanticService
from services.cache_manager import cached_search_results
from db.job_repository import get_complete_job_details
import os

logger = logging.getLogger(__name__)


@dataclass
class ProductionSearchResult:
    """Complete search result with all production features"""
    job_id: str
    title: str
    keywords: str
    description: str
    
    # Scoring information
    bm25_score: float
    dense_score: float
    cross_encoder_score: float
    final_score: float
    
    # Match analysis
    confidence: str
    match_reasons: List[str]
    matched_skills: List[str]
    sector_prediction: Optional[Dict[str, Any]]
    
    # Additional job details
    organization_name: Optional[str]
    location: Optional[str]
    experience_required: Optional[int]
    salary_range: Optional[Dict[str, float]]


class ProductionSearchService:
    """Production-level search service orchestrating all components"""
    
    def __init__(self, embedding_service):
        self.embedding_service = embedding_service
        
        # Initialize all services
        self.hybrid_search = HybridSearchService(embedding_service)
        self.query_service = EnhancedQueryService()
        self.skill_taxonomy = SkillTaxonomyService()
        self.cross_encoder = CrossEncoderService()
        
        # Initialize dynamic semantic service if Azure OpenAI is configured
        azure_openai_key = os.getenv('AZURE_OPENAI_API_KEY')
        azure_endpoint = os.getenv('AZURE_OPENAI_ENDPOINT')
        
        if azure_openai_key and azure_endpoint:
            self.semantic_service = DynamicSemanticService(azure_openai_key)
        else:
            logger.warning("Azure OpenAI not configured - semantic search will be limited")
            self.semantic_service = None
        
        self.is_initialized = False

    async def initialize(self, force_retrain: bool = False):
        """Initialize all production services"""
        try:
            logger.info("Initializing production search service...")
            
            # Initialize services in dependency order
            await self.hybrid_search.initialize_hybrid_index(force_retrain)
            await self.skill_taxonomy.initialize_and_train(force_retrain)
            await self.cross_encoder.initialize()
            
            # Warm up models
            await self.cross_encoder.warm_up()
            
            self.is_initialized = True
            logger.info("Production search service initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize production search service: {e}")
            raise

    @cached_search_results(ttl=1800)  # 30 minutes cache
    async def search_jobs(
        self,
        query: str,
        skills: Optional[List[str]] = None,
        top_k: int = 20
    ) -> Dict[str, Any]:
        """Production job search with full pipeline"""
        
        if not self.is_initialized:
            raise ValueError("Production search service not initialized")
        
        start_time = asyncio.get_event_loop().time()
        
        try:
            # Step 1: Enhanced Query Analysis
            logger.info(f"Analyzing query: {query[:100]}...")
            query_analysis = await self.query_service.analyze_query(query)
            
            # Use analyzed skills or provided skills
            search_skills = skills or query_analysis.skills
            
            if not search_skills:
                logger.warning("No skills identified in query")
                return {
                    'results': [],
                    'query_analysis': asdict(query_analysis),
                    'total_found': 0,
                    'processing_time_ms': 0,
                    'pipeline_used': 'no_skills'
                }
            
            # Step 2: AI-Powered Semantic Enhancement (if available)
            semantic_enhancement = {}
            if self.semantic_service:
                try:
                    logger.info(f"Applying AI semantic enhancement to {len(search_skills)} skills...")
                    # Determine sector context from query analysis (using functional area)
                    sector_context = getattr(query_analysis, 'functional_area_hint', None)
                    
                    semantic_enhancement = await self.semantic_service.enhance_search_with_ai(
                        search_skills, sector_context
                    )
                    
                    # Use enhanced skills for search
                    expanded_skills = semantic_enhancement.get('enhanced_skills', search_skills)
                    logger.info(f"AI enhanced skills: {len(search_skills)} → {len(expanded_skills)}")
                    expanded_skills = expanded_skills[:10]
                    logger.info(f"Expanded skills: {expanded_skills}")
                    
                except Exception as e:
                    logger.warning(f"AI semantic enhancement failed: {e}")
                    expanded_skills = search_skills
            else:
                # Fallback to traditional skill expansion
                logger.info(f"Expanding {len(search_skills)} skills using taxonomy...")
                skill_expansion = await self.skill_taxonomy.expand_skills(search_skills)
                expanded_skills = skill_expansion['expanded_skills']
            
            # Step 3: Hybrid Search
            logger.info(f"Performing hybrid search with {len(expanded_skills)} expanded skills...")
            search_query = " ".join(expanded_skills)
            hybrid_results = await self.hybrid_search.hybrid_search(search_query, top_k * 2)
            
            if not hybrid_results:
                return {
                    'results': [],
                    'query_analysis': asdict(query_analysis),
                    'skill_expansion': skill_expansion,
                    'total_found': 0,
                    'processing_time_ms': int((asyncio.get_event_loop().time() - start_time) * 1000),
                    'pipeline_used': 'no_results'
                }
            
            # Step 4: Convert to format expected by cross-encoder
            jobs_for_reranking = []
            for result in hybrid_results:
                job_dict = {
                    'ncspjobid': result.job_id,
                    'title': result.title,
                    'keywords': result.keywords,
                    'description': result.description,
                    'combined_score': result.combined_score,
                    'bm25_score': result.bm25_score,
                    'dense_score': result.dense_score
                }
                jobs_for_reranking.append(job_dict)
            
            # Step 5: Cross-Encoder Reranking
            logger.info(f"Reranking {len(jobs_for_reranking)} jobs with cross-encoder...")
            try:
                reranked_results = await self.cross_encoder.rerank_jobs(
                    skills=expanded_skills,
                    jobs=jobs_for_reranking,
                    query_analysis=asdict(query_analysis),
                    top_k=top_k
                )
                pipeline_used = 'full_pipeline'
            except Exception as e:
                logger.warning(f"Cross-encoder failed, using fallback: {e}")
                reranked_results = FallbackRerankingService.rerank_jobs(
                    skills=expanded_skills,
                    jobs=jobs_for_reranking,
                    query_analysis=asdict(query_analysis),
                    top_k=top_k
                )
                pipeline_used = 'fallback_reranking'
            
            # Step 6: Get Complete Job Details
            job_ids = [result.job_id for result in reranked_results]
            complete_job_details = await get_complete_job_details(job_ids)
            
            # Step 7: Build Final Results
            final_results = []
            for rerank_result in reranked_results:
                # Find complete job details
                complete_job = next(
                    (j for j in complete_job_details if j["ncspjobid"] == rerank_result.job_id),
                    {}
                )
                
                # Predict sector for this job
                sector_prediction = None
                try:
                    job_text = f"{rerank_result.title} {rerank_result.description}"
                    sector_pred = self.skill_taxonomy.predict_sector(search_skills, job_text)
                    sector_prediction = asdict(sector_pred)
                except Exception as e:
                    logger.warning(f"Sector prediction failed: {e}")
                
                # Build production result
                production_result = ProductionSearchResult(
                    job_id=rerank_result.job_id,
                    title=rerank_result.title,
                    keywords=rerank_result.keywords,
                    description=rerank_result.description,
                    bm25_score=rerank_result.original_score if hasattr(rerank_result, 'original_score') else 0.0,
                    dense_score=0.0,  # From hybrid search
                    cross_encoder_score=rerank_result.cross_encoder_score,
                    final_score=rerank_result.final_score,
                    confidence=rerank_result.confidence,
                    match_reasons=rerank_result.match_reasons,
                    matched_skills=self._identify_matched_skills(search_skills, rerank_result),
                    sector_prediction=sector_prediction,
                    organization_name=complete_job.get('organization_name'),
                    location=f"{complete_job.get('districtname', '')}, {complete_job.get('statename', '')}".strip(', '),
                    experience_required=complete_job.get('aveexp'),
                    salary_range={
                        'min': complete_job.get('minimum_wages') or 0,
                        'max': complete_job.get('maximum_wages') or 0,
                        'avg': complete_job.get('avewage') or 0
                    } if complete_job.get('avewage') else None
                )
                
                final_results.append(asdict(production_result))
            
            processing_time_ms = int((asyncio.get_event_loop().time() - start_time) * 1000)
            
            logger.info(f"Production search completed: {len(final_results)} results in {processing_time_ms}ms")
            
            # Build comprehensive response
            response = {
                'results': final_results,
                'query_analysis': asdict(query_analysis),
                'search_stats': {
                    'hybrid_results_count': len(hybrid_results),
                    'reranked_results_count': len(reranked_results),
                    'final_results_count': len(final_results)
                },
                'total_found': len(final_results),
                'processing_time_ms': processing_time_ms,
                'pipeline_used': pipeline_used
            }
            
            # Add semantic enhancement data if available
            if semantic_enhancement:
                response['semantic_enhancement'] = semantic_enhancement
            elif 'skill_expansion' in locals():
                response['skill_expansion'] = skill_expansion
            
            return response
            
        except Exception as e:
            logger.error(f"Production search failed: {e}")
            raise

    def _identify_matched_skills(self, search_skills: List[str], rerank_result) -> List[str]:
        """Identify which skills were actually matched in the job"""
        matched_skills = []
        
        job_text = f"{rerank_result.title} {rerank_result.keywords} {rerank_result.description}".lower()
        
        for skill in search_skills:
            skill_lower = skill.lower()
            if skill_lower in job_text:
                matched_skills.append(skill)
            else:
                # Check for partial matches
                skill_words = skill_lower.split()
                for word in skill_words:
                    if len(word) > 3 and word in job_text:
                        matched_skills.append(f"{skill} (partial)")
                        break
        
        return matched_skills

    async def get_search_suggestions(self, partial_query: str, context_skills: List[str] = None) -> Dict[str, Any]:
        """Get intelligent search suggestions using AI when available"""
        try:
            # Use AI-powered suggestions if available
            if self.semantic_service and len(partial_query.strip()) >= 2:
                try:
                    ai_suggestions = await self.semantic_service.smart_autocomplete(
                        partial_query, context_skills, limit=10
                    )
                    
                    if ai_suggestions:
                        return {
                            'suggestions': ai_suggestions,
                            'source': 'ai_powered',
                            'query_length': len(partial_query),
                            'has_context': bool(context_skills)
                        }
                except Exception as e:
                    logger.warning(f"AI autocomplete failed, falling back: {e}")
            
            # Fallback to traditional suggestions
            skill_suggestions = self.query_service.get_skill_suggestions(partial_query)
            
            # Analyze partial query if long enough
            if len(partial_query) >= 3:
                query_analysis = await self.query_service.analyze_query(partial_query)
                
                # Get related skills
                related_skills = []
                if query_analysis.skills:
                    related_skills = self.query_service.get_related_skills(query_analysis.skills)
                
                return {
                    'skill_suggestions': skill_suggestions,
                    'related_skills': related_skills[:10],
                    'query_type': query_analysis.query_type,
                    'detected_skills': query_analysis.skills,
                    'source': 'rule_based'
                }
            else:
                return {
                    'skill_suggestions': skill_suggestions,
                    'related_skills': [],
                    'query_type': 'incomplete',
                    'detected_skills': [],
                    'source': 'rule_based'
                }
                
        except Exception as e:
            logger.error(f"Failed to get search suggestions: {e}")
            return {
                'skill_suggestions': [],
                'related_skills': [],
                'query_type': 'error',
                'detected_skills': [],
                'source': 'error'
            }

    async def get_service_status(self) -> Dict[str, Any]:
        """Get status of all production services"""
        return {
            'is_initialized': self.is_initialized,
            'hybrid_search': self.hybrid_search.get_search_stats(),
            'skill_taxonomy': self.skill_taxonomy.get_skill_statistics(),
            'cross_encoder': self.cross_encoder.get_model_info(),
            'ai_semantic_service': {
                'available': self.semantic_service is not None,
                'azure_openai_configured': bool(os.getenv('AZURE_OPENAI_API_KEY') and os.getenv('AZURE_OPENAI_ENDPOINT')),
                'deployment': os.getenv('AZURE_GPT_DEPLOYMENT')
            },
            'embedding_service': {
                'type': 'azure' if os.getenv('AZURE_EMBEDDING_DEPLOYMENT') else 'local',
                'deployment': os.getenv('AZURE_EMBEDDING_DEPLOYMENT'),
                'dimension': getattr(self.embedding_service, 'embedding_dimension', 384)
            },
            'services_ready': {
                'hybrid_search': self.hybrid_search.is_loaded,
                'skill_taxonomy': self.skill_taxonomy.is_trained,
                'cross_encoder': self.cross_encoder.is_loaded,
                'ai_semantic': self.semantic_service is not None
            }
        }

    async def retrain_models(self):
        """Retrain all models with latest data"""
        logger.info("Retraining production models...")
        try:
            await self.skill_taxonomy.initialize_and_train(force_retrain=True)
            await self.hybrid_search.initialize_hybrid_index(force_rebuild=True)
            logger.info("Models retrained successfully")
        except Exception as e:
            logger.error(f"Model retraining failed: {e}")
            raise