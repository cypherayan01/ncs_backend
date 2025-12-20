import logging
import asyncio
import threading
from typing import List, Dict, Tuple, Any, Optional
from dataclasses import dataclass

import numpy as np
from sentence_transformers import CrossEncoder
import torch

from config.settings import embedding_executor

logger = logging.getLogger(__name__)


@dataclass
class RerankResult:
    """Represents a reranked search result"""
    job_id: str
    title: str
    keywords: str
    description: str
    original_score: float
    cross_encoder_score: float
    final_score: float
    rank: int
    confidence: str
    match_reasons: List[str]


class CrossEncoderService:
    """Production-level cross-encoder reranking service"""
    
    def __init__(self):
        self.model = None
        self.is_loaded = False
        self._lock = threading.Lock()
        
        # Model configuration
        self.model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
        self.batch_size = 8
        self.max_length = 512
        
        # Scoring weights
        self.cross_encoder_weight = 0.6
        self.original_score_weight = 0.4

    def _initialize_model(self):
        """Initialize cross-encoder model"""
        try:
            logger.info(f"Loading cross-encoder model: {self.model_name}")
            
            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Using device: {device}")
            
            self.model = CrossEncoder(
                self.model_name,
                max_length=self.max_length,
                device=device
            )
            
            # Test model with dummy input
            test_score = self.model.predict([("test query", "test document")])
            logger.info(f"Cross-encoder model loaded successfully. Test score: {test_score[0]:.3f}")
            
            self.is_loaded = True
            
        except Exception as e:
            logger.error(f"Failed to load cross-encoder model: {e}")
            raise

    async def initialize(self):
        """Async initialization of cross-encoder model"""
        if self.is_loaded:
            logger.info("Cross-encoder model already loaded")
            return
            
        with self._lock:
            if not self.is_loaded:
                loop = asyncio.get_event_loop()
                await loop.run_in_executor(
                    embedding_executor,
                    self._initialize_model
                )

    def _prepare_query_text(self, skills: List[str], query_analysis: Optional[Dict] = None) -> str:
        """Prepare comprehensive query text for cross-encoder"""
        query_parts = []
        
        # Add skills
        if skills:
            query_parts.append(f"Skills: {', '.join(skills)}")
        
        # Add context from query analysis if available
        if query_analysis:
            if query_analysis.get('technical_level'):
                query_parts.append(f"Level: {query_analysis['technical_level']}")
            
            if query_analysis.get('skill_categories'):
                categories = list(query_analysis['skill_categories'].keys())
                query_parts.append(f"Categories: {', '.join(categories)}")
        
        return " | ".join(query_parts) if query_parts else " ".join(skills)

    def _prepare_job_text(self, job: Dict[str, Any]) -> str:
        """Prepare comprehensive job text for cross-encoder"""
        text_parts = []
        
        # Add title (high importance)
        if job.get('title'):
            text_parts.append(f"Title: {job['title']}")
        
        # Add keywords (high importance)
        if job.get('keywords'):
            text_parts.append(f"Required Skills: {job['keywords']}")
        
        # Add description (medium importance, truncated)
        if job.get('description'):
            desc = job['description'][:300]  # Limit description length
            text_parts.append(f"Description: {desc}")
        
        return " | ".join(text_parts)

    def _batch_predict_scores(self, query_job_pairs: List[Tuple[str, str]]) -> List[float]:
        """Predict relevance scores in batches for efficiency"""
        try:
            # Use cross-encoder to predict relevance scores
            scores = self.model.predict(query_job_pairs)
            
            # Normalize scores to 0-1 range using sigmoid
            normalized_scores = []
            for score in scores:
                # Cross-encoder scores are typically in range [-10, 10]
                # Apply sigmoid to get 0-1 range
                normalized_score = 1 / (1 + np.exp(-score))
                normalized_scores.append(float(normalized_score))
            
            return normalized_scores
            
        except Exception as e:
            logger.error(f"Batch prediction failed: {e}")
            # Return default scores if prediction fails
            return [0.5] * len(query_job_pairs)

    async def rerank_jobs(
        self,
        skills: List[str],
        jobs: List[Dict[str, Any]],
        query_analysis: Optional[Dict] = None,
        top_k: Optional[int] = None
    ) -> List[RerankResult]:
        """Rerank jobs using cross-encoder model"""
        
        if not self.is_loaded:
            await self.initialize()
        
        if not jobs:
            return []
        
        logger.info(f"Reranking {len(jobs)} jobs using cross-encoder")
        
        # Prepare query text
        query_text = self._prepare_query_text(skills, query_analysis)
        
        # Prepare job texts and query-job pairs
        job_texts = []
        query_job_pairs = []
        
        for job in jobs:
            job_text = self._prepare_job_text(job)
            job_texts.append(job_text)
            query_job_pairs.append((query_text, job_text))
        
        # Get cross-encoder scores in batches
        cross_encoder_scores = await self._async_batch_predict(query_job_pairs)
        
        # Create reranked results
        rerank_results = []
        for i, (job, cross_score) in enumerate(zip(jobs, cross_encoder_scores)):
            # Get original score (from BM25/dense search)
            original_score = job.get('combined_score', job.get('similarity', 0.0))
            
            # Calculate final score
            final_score = (
                self.cross_encoder_weight * cross_score +
                self.original_score_weight * original_score
            )
            
            # Generate match reasons
            match_reasons = self._generate_match_reasons(skills, job, cross_score)
            
            # Determine confidence level
            confidence = self._determine_confidence(cross_score, original_score)
            
            result = RerankResult(
                job_id=job['ncspjobid'],
                title=job.get('title', ''),
                keywords=job.get('keywords', ''),
                description=job.get('description', '')[:200] if job.get('description') else '',
                original_score=original_score,
                cross_encoder_score=cross_score,
                final_score=final_score,
                rank=i + 1,  # Will be updated after sorting
                confidence=confidence,
                match_reasons=match_reasons
            )
            
            rerank_results.append(result)
        
        # Sort by final score
        rerank_results.sort(key=lambda x: x.final_score, reverse=True)
        
        # Update ranks
        for i, result in enumerate(rerank_results):
            result.rank = i + 1
        
        # Limit results if top_k specified
        if top_k:
            rerank_results = rerank_results[:top_k]
        
        logger.info(f"Cross-encoder reranking completed. Top score: {rerank_results[0].final_score:.3f}")
        
        return rerank_results

    async def _async_batch_predict(self, query_job_pairs: List[Tuple[str, str]]) -> List[float]:
        """Async wrapper for batch prediction"""
        loop = asyncio.get_event_loop()
        
        # Process in smaller batches to avoid memory issues
        all_scores = []
        
        for i in range(0, len(query_job_pairs), self.batch_size):
            batch = query_job_pairs[i:i + self.batch_size]
            
            # Run batch prediction in thread pool
            batch_scores = await loop.run_in_executor(
                embedding_executor,
                self._batch_predict_scores,
                batch
            )
            
            all_scores.extend(batch_scores)
            
            # Small delay between batches to prevent overwhelming
            if len(query_job_pairs) > self.batch_size:
                await asyncio.sleep(0.01)
        
        return all_scores

    def _generate_match_reasons(self, skills: List[str], job: Dict[str, Any], cross_score: float) -> List[str]:
        """Generate human-readable reasons for job match"""
        reasons = []
        
        job_keywords = job.get('keywords', '').lower()
        job_title = job.get('title', '').lower()
        job_description = job.get('description', '').lower()
        
        # Check for direct skill matches
        matched_skills = []
        for skill in skills:
            skill_lower = skill.lower()
            if (skill_lower in job_keywords or 
                skill_lower in job_title or 
                skill_lower in job_description):
                matched_skills.append(skill)
        
        if matched_skills:
            reasons.append(f"Direct skill match: {', '.join(matched_skills[:3])}")
        
        # Check for title relevance
        if any(skill.lower() in job_title for skill in skills):
            reasons.append("Relevant job title")
        
        # Check cross-encoder confidence
        if cross_score > 0.8:
            reasons.append("High semantic similarity")
        elif cross_score > 0.6:
            reasons.append("Good semantic match")
        elif cross_score > 0.4:
            reasons.append("Moderate relevance")
        
        # Check for partial matches
        partial_matches = []
        for skill in skills:
            skill_words = skill.lower().split()
            for word in skill_words:
                if len(word) > 3 and (word in job_keywords or word in job_description):
                    partial_matches.append(word)
        
        if partial_matches:
            reasons.append(f"Related terms: {', '.join(set(partial_matches[:3]))}")
        
        return reasons if reasons else ["General relevance"]

    def _determine_confidence(self, cross_score: float, original_score: float) -> str:
        """Determine confidence level for the match"""
        # Combine both scores for confidence assessment
        combined_confidence = (cross_score + original_score) / 2
        
        if combined_confidence >= 0.8:
            return "high"
        elif combined_confidence >= 0.6:
            return "medium"
        elif combined_confidence >= 0.4:
            return "low"
        else:
            return "very_low"

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model"""
        return {
            'model_name': self.model_name,
            'is_loaded': self.is_loaded,
            'device': str(self.model.device) if self.model else None,
            'max_length': self.max_length,
            'batch_size': self.batch_size,
            'cross_encoder_weight': self.cross_encoder_weight,
            'original_score_weight': self.original_score_weight
        }

    async def warm_up(self):
        """Warm up the model with dummy predictions"""
        if not self.is_loaded:
            await self.initialize()
        
        logger.info("Warming up cross-encoder model...")
        
        # Run a few dummy predictions to warm up the model
        dummy_pairs = [
            ("python developer", "Python programming job"),
            ("java engineer", "Java software development position"),
            ("data scientist", "Data analysis and machine learning role")
        ]
        
        try:
            await self._async_batch_predict(dummy_pairs)
            logger.info("Cross-encoder model warmed up successfully")
        except Exception as e:
            logger.warning(f"Model warm-up failed: {e}")


class FallbackRerankingService:
    """Fallback reranking service when cross-encoder is not available"""
    
    @staticmethod
    def rerank_jobs(
        skills: List[str],
        jobs: List[Dict[str, Any]],
        query_analysis: Optional[Dict] = None,
        top_k: Optional[int] = None
    ) -> List[RerankResult]:
        """Fallback reranking using rule-based scoring"""
        logger.info(f"Using fallback reranking for {len(jobs)} jobs")
        
        rerank_results = []
        
        for i, job in enumerate(jobs):
            # Calculate fallback score
            fallback_score = FallbackRerankingService._calculate_fallback_score(skills, job)
            original_score = job.get('combined_score', job.get('similarity', 0.0))
            
            # Combine scores
            final_score = (0.3 * fallback_score + 0.7 * original_score)
            
            result = RerankResult(
                job_id=job['ncspjobid'],
                title=job.get('title', ''),
                keywords=job.get('keywords', ''),
                description=job.get('description', '')[:200] if job.get('description') else '',
                original_score=original_score,
                cross_encoder_score=fallback_score,
                final_score=final_score,
                rank=i + 1,
                confidence="medium",
                match_reasons=["Rule-based matching"]
            )
            
            rerank_results.append(result)
        
        # Sort by final score
        rerank_results.sort(key=lambda x: x.final_score, reverse=True)
        
        # Update ranks and limit results
        for i, result in enumerate(rerank_results):
            result.rank = i + 1
        
        if top_k:
            rerank_results = rerank_results[:top_k]
        
        return rerank_results

    @staticmethod
    def _calculate_fallback_score(skills: List[str], job: Dict[str, Any]) -> float:
        """Calculate fallback relevance score using rule-based matching"""
        job_text = f"{job.get('title', '')} {job.get('keywords', '')} {job.get('description', '')[:200]}".lower()
        
        skill_matches = 0
        total_skills = len(skills)
        
        for skill in skills:
            skill_lower = skill.lower()
            if skill_lower in job_text:
                skill_matches += 1
            else:
                # Check for partial word matches
                skill_words = skill_lower.split()
                for word in skill_words:
                    if len(word) > 3 and word in job_text:
                        skill_matches += 0.5
                        break
        
        # Normalize score
        if total_skills > 0:
            score = min(skill_matches / total_skills, 1.0)
        else:
            score = 0.5
        
        return score