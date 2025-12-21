"""
Optimized Vector Store Adapter
=============================

Drop-in replacement adapter for existing FAISS vector store that uses
the optimized embedding pipeline while maintaining backward compatibility.

This adapter integrates seamlessly with existing codebase:
- Maintains same interface as existing FAISSVectorStore
- Uses optimized embedding pipeline internally
- Preserves all downstream job_id → DB fetch logic
- No changes required to existing business logic
"""

import os
import asyncio
import pickle
import threading
import logging
from typing import List, Dict, Optional, Any

import numpy as np
import faiss
import asyncpg
from fastapi import HTTPException

from config.database import DB_CONFIG
from .optimized_embedding_pipeline import OptimizedEmbeddingService, OptimizedVectorIngestionPipeline

logger = logging.getLogger(__name__)


class OptimizedFAISSVectorStore:
    """
    Drop-in replacement for existing FAISSVectorStore with optimized embedding pipeline.
    
    Maintains exact same interface but uses production-grade embedding service internally.
    All existing downstream logic (job_id lookup, DB fetch, response formatting) remains unchanged.
    """
    
    def __init__(self, dimension: int = 384):
        # Auto-detect embedding dimension (same logic as original)
        azure_embedding = os.getenv('AZURE_EMBEDDING_DEPLOYMENT')
        if azure_embedding and 'ada-002' in azure_embedding:
            self.dimension = 1536  # Azure Ada-002 dimension
        else:
            self.dimension = dimension  # Default/local dimension
            
        # Existing FAISS components (unchanged)
        self.index = None
        self.job_metadata = []
        self.is_loaded = False
        self._lock = threading.Lock()
        self.index_file = "faiss_job_index.bin"
        self.metadata_file = "job_metadata.pkl"
        
        # NEW: Optimized embedding service
        self.optimized_embedding_service = OptimizedEmbeddingService()
        self.ingestion_pipeline = OptimizedVectorIngestionPipeline(self.optimized_embedding_service)
        
        logger.info(f"Initialized optimized FAISS vector store with dimension: {self.dimension}")

    async def load_jobs_from_db(self, force_reload: bool = False, embedding_service=None):
        """
        BACKWARD COMPATIBLE: Main entry point that existing code calls.
        
        Now uses optimized embedding pipeline internally but maintains same interface.
        The embedding_service parameter is ignored in favor of optimized service.
        """
        if self.is_loaded and not force_reload:
            logger.info("FAISS index already loaded")
            return

        with self._lock:
            try:
                # Try to load existing index first (same as original)
                if not force_reload and os.path.exists(self.index_file) and os.path.exists(self.metadata_file):
                    logger.info("Loading existing FAISS index from disk...")
                    self.index = faiss.read_index(self.index_file)

                    with open(self.metadata_file, 'rb') as f:
                        self.job_metadata = pickle.load(f)

                    logger.info(f"Loaded FAISS index with {self.index.ntotal} jobs")
                    self.is_loaded = True
                    return

                logger.info("Building new FAISS index with optimized pipeline...")
                await self._build_optimized_index()

            except Exception as e:
                logger.error(f"Failed to load jobs into FAISS: {e}")
                raise HTTPException(status_code=503, detail="Failed to initialize job search index")

    async def _fetch_jobs_from_database(self) -> List[Dict[str, Any]]:
        """Fetch all jobs from database (same as original implementation)"""
        conn = await asyncpg.connect(**DB_CONFIG)
        try:
            rows = await conn.fetch("""
                SELECT ncspjobid, title, keywords, description
                FROM vacancies_summary
                WHERE (keywords IS NOT NULL AND keywords != '')
                   OR (description IS NOT NULL AND description != '')
                ORDER BY ncspjobid;
            """)

            if not rows:
                logger.warning("No jobs found in database")
                return []

            logger.info(f"Found {len(rows)} jobs in database")
            return [dict(row) for row in rows]

        finally:
            await conn.close()

    def _prepare_job_data(self, job_rows: List[Dict[str, Any]]) -> tuple[List[str], List[Dict]]:
        """
        Prepare job texts and metadata (same logic as original)
        """
        job_texts = []
        job_metadata = []

        for row in job_rows:
            # Combine title, keywords, and description for embedding (same as original)
            text_parts = []
            if row['title']:
                text_parts.append(row['title'])
            if row['keywords']:
                text_parts.append(row['keywords'])
            if row['description']:
                desc = row['description'][:500] if row['description'] else ""
                if desc:
                    text_parts.append(desc)

            job_text = " ".join(text_parts)
            job_texts.append(job_text)

            # Preserve exact same metadata structure
            job_metadata.append({
                'ncspjobid': row['ncspjobid'],
                'title': row['title'],
                'keywords': row['keywords'],
                'description': row['description']
            })

        return job_texts, job_metadata

    async def _build_optimized_index(self) -> None:
        """Build FAISS index using optimized embedding pipeline"""
        start_time = asyncio.get_event_loop().time()
        
        # Fetch jobs from database
        job_rows = await self._fetch_jobs_from_database()
        if not job_rows:
            return

        # Prepare texts and metadata (same as original)
        job_texts, self.job_metadata = self._prepare_job_data(job_rows)

        # NEW: Use optimized embedding pipeline
        logger.info("Generating embeddings with optimized pipeline...")
        embeddings = await self.optimized_embedding_service.embed_documents_optimized(job_texts)

        # Build FAISS index (same as original)
        self.index = faiss.IndexFlatIP(self.dimension)

        # Add embeddings to index
        embeddings_array = np.array(embeddings, dtype=np.float32)
        faiss.normalize_L2(embeddings_array)
        self.index.add(embeddings_array)

        # Save index and metadata to disk (same as original)
        faiss.write_index(self.index, self.index_file)
        with open(self.metadata_file, 'wb') as f:
            pickle.dump(self.job_metadata, f)

        elapsed = asyncio.get_event_loop().time() - start_time
        logger.info(f"Built optimized FAISS index with {self.index.ntotal} jobs in {elapsed:.2f} seconds")
        self.is_loaded = True

    async def search_similar_jobs(self, query_embedding: List[float], top_k: int = 10) -> List[Dict]:
        """
        BACKWARD COMPATIBLE: Search interface remains exactly the same.
        
        All downstream processing (job_id lookup, DB fetch, response formatting) unchanged.
        """
        if not self.is_loaded or self.index is None:
            raise HTTPException(status_code=503, detail="Job search index not available")

        try:
            # Normalize query vector (same as original)
            query_vector = np.array([query_embedding], dtype=np.float32)
            faiss.normalize_L2(query_vector)

            # Search (same as original)
            similarities, indices = self.index.search(query_vector, min(top_k, self.index.ntotal))

            # Prepare results (same as original - preserves exact same format)
            results = []
            for i, (similarity, idx) in enumerate(zip(similarities[0], indices[0])):
                if idx >= 0 and float(similarity) > 0.4:
                    job_data = self.job_metadata[idx].copy()
                    job_data['similarity'] = float(similarity)
                    results.append(job_data)

            logger.info(f"FAISS search: found {len(indices[0])} total results, {len(results)} passed similarity threshold (>0.4)")
            logger.info(f"Top similarity scores: {similarities[0][:min(10, len(similarities[0]))].tolist()}")
            return results

        except Exception as e:
            logger.error(f"FAISS search failed: {e}")
            raise HTTPException(status_code=500, detail="Job search failed")

    async def add_new_jobs(self, new_job_texts: List[str], new_job_metadata: List[Dict]) -> None:
        """
        Add new jobs to existing index using optimized pipeline
        """
        if not self.is_loaded:
            logger.warning("Index not loaded, cannot add jobs")
            return
        
        logger.info(f"Adding {len(new_job_texts)} new jobs to optimized index")
        
        try:
            # Generate embeddings using optimized service
            embeddings = await self.optimized_embedding_service.embed_documents_optimized(new_job_texts)
            
            # Add to FAISS index
            embeddings_array = np.array(embeddings, dtype=np.float32)
            faiss.normalize_L2(embeddings_array)
            
            with self._lock:
                self.index.add(embeddings_array)
                self.job_metadata.extend(new_job_metadata)
                
                # Save updated index
                faiss.write_index(self.index, self.index_file)
                with open(self.metadata_file, 'wb') as f:
                    pickle.dump(self.job_metadata, f)
            
            logger.info(f"Successfully added {len(new_job_texts)} jobs to optimized index")
            
        except Exception as e:
            logger.error(f"Failed to add new jobs: {e}")
            raise

    async def rebuild_index_full(self, force: bool = True) -> Dict[str, Any]:
        """
        Full index rebuild with optimization statistics
        """
        logger.info("Starting full index rebuild with optimized pipeline")
        
        try:
            await self.load_jobs_from_db(force_reload=force)
            
            # Get performance stats from optimized service
            cache_stats = await self.optimized_embedding_service.get_cache_stats()
            
            return {
                "status": "completed",
                "total_jobs": self.index.ntotal if self.index else 0,
                "optimization_stats": cache_stats
            }
            
        except Exception as e:
            logger.error(f"Full index rebuild failed: {e}")
            return {
                "status": "failed",
                "error": str(e)
            }

    async def get_optimization_stats(self) -> Dict[str, Any]:
        """Get performance statistics from optimized pipeline"""
        try:
            cache_stats = await self.optimized_embedding_service.get_cache_stats()
            
            return {
                "faiss_index_size": self.index.ntotal if self.index else 0,
                "embedding_cache_stats": cache_stats,
                "is_loaded": self.is_loaded
            }
        except Exception as e:
            logger.error(f"Failed to get optimization stats: {e}")
            return {"error": str(e)}

    async def cleanup(self) -> None:
        """Cleanup optimized service resources"""
        try:
            await self.optimized_embedding_service.stop_workers()
            logger.info("Cleaned up optimized embedding service")
        except Exception as e:
            logger.warning(f"Cleanup warning: {e}")

    # BACKWARD COMPATIBILITY: Keep original method signature for existing code
    async def _generate_job_embeddings(self, job_texts: List[str], embedding_service=None) -> List[List[float]]:
        """
        Legacy method signature - redirects to optimized service
        The embedding_service parameter is ignored in favor of optimized service
        """
        logger.info("Legacy method called - redirecting to optimized service")
        return await self.optimized_embedding_service.embed_documents_optimized(job_texts)


class OptimizedVectorStoreFactory:
    """
    Factory to create optimized vector store with different configurations
    """
    
    @staticmethod
    def create_for_production(dimension: Optional[int] = None) -> OptimizedFAISSVectorStore:
        """Create optimized vector store for production use"""
        return OptimizedFAISSVectorStore(dimension or 1536)
    
    @staticmethod
    def create_for_development(dimension: Optional[int] = None) -> OptimizedFAISSVectorStore:
        """Create optimized vector store for development with smaller batches"""
        store = OptimizedFAISSVectorStore(dimension or 384)
        # Override config for development
        store.optimized_embedding_service.config.embed_batch_size = 32
        store.optimized_embedding_service.config.embed_concurrency = 3
        return store


# INTEGRATION HELPER: Drop-in replacement function
def create_optimized_vector_store(dimension: int = 384) -> OptimizedFAISSVectorStore:
    """
    Drop-in replacement for existing vector store creation.
    
    Change your existing code from:
        vector_store = FAISSVectorStore(dimension)
    To:
        vector_store = create_optimized_vector_store(dimension)
    
    Everything else remains the same!
    """
    return OptimizedFAISSVectorStore(dimension)


# MIGRATION EXAMPLE: How to update existing code
"""
MIGRATION GUIDE:
===============

BEFORE (Original Code):
```python
from services.vector_store import FAISSVectorStore

vector_store = FAISSVectorStore(dimension=1536)
await vector_store.load_jobs_from_db(force_reload=False, embedding_service=some_service)
results = await vector_store.search_similar_jobs(query_embedding, top_k=10)
```

AFTER (Optimized Code):
```python
from services.optimized_vector_store_adapter import create_optimized_vector_store

vector_store = create_optimized_vector_store(dimension=1536)
await vector_store.load_jobs_from_db(force_reload=False)  # embedding_service param ignored
results = await vector_store.search_similar_jobs(query_embedding, top_k=10)  # Same interface!

# NEW: Get optimization stats
stats = await vector_store.get_optimization_stats()
print(f"Cache hit rate: {stats['embedding_cache_stats']['hit_rate_percent']:.1f}%")

# NEW: Clean up when done
await vector_store.cleanup()
```

That's it! All your downstream job processing logic remains exactly the same.
"""