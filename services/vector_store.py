import os
import asyncio
import pickle
import threading
import logging
import time
from typing import List, Dict, Optional

import numpy as np
import faiss
import asyncpg
from fastapi import HTTPException

from config.database import DB_CONFIG
from .optimized_embedding_pipeline import OptimizedEmbeddingService

logger = logging.getLogger(__name__)


class FAISSVectorStore:
    """FAISS-based vector store for job similarity search with optimized embedding pipeline"""

    def __init__(self, dimension: int = 384):
        # Auto-detect embedding dimension from environment
        azure_embedding = os.getenv('AZURE_EMBEDDING_DEPLOYMENT')
        if azure_embedding and 'ada-002' in azure_embedding:
            self.dimension = 1536  # Azure Ada-002 dimension
        else:
            self.dimension = dimension  # Default/local dimension
        self.index = None
        self.job_metadata = []
        self.is_loaded = False
        self._lock = threading.Lock()
        # Enhanced caching with directory structure (consistent with hybrid_search_service)
        self.cache_dir = "faiss_cache" 
        os.makedirs(self.cache_dir, exist_ok=True)
        self.index_file = os.path.join(self.cache_dir, "faiss_job_index.bin")
        self.metadata_file = os.path.join(self.cache_dir, "job_metadata.pkl")
        
        # NEW: Optimized embedding service for faster processing
        self.optimized_embedding_service = OptimizedEmbeddingService()
        
        logger.info(f"Initialized FAISS vector store with optimized pipeline, dimension: {self.dimension}")

    async def load_jobs_from_db(self, force_reload: bool = False, embedding_service=None):
        """Load jobs from PostgreSQL and build/load FAISS index"""
        if self.is_loaded and not force_reload:
            logger.info("FAISS index already loaded")
            return

        with self._lock:
            try:
                # Try to load existing index first
                if not force_reload and os.path.exists(self.index_file) and os.path.exists(self.metadata_file):
                    logger.info("Loading existing FAISS index from disk...")
                    self.index = faiss.read_index(self.index_file)

                    with open(self.metadata_file, 'rb') as f:
                        self.job_metadata = pickle.load(f)

                    logger.info(f"Loaded FAISS index with {self.index.ntotal} jobs")
                    self.is_loaded = True
                    return

                logger.info("Building new FAISS index from database with optimized pipeline...")
                start_time = time.time()

                # Connect to database and fetch jobs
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
                        return

                    logger.info(f"Found {len(rows)} jobs in database")

                    # Prepare job texts and metadata
                    job_texts = []
                    self.job_metadata = []

                    for row in rows:
                        # Combine title, keywords, and description for embedding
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

                        self.job_metadata.append({
                            'ncspjobid': row['ncspjobid'],
                            'title': row['title'],
                            'keywords': row['keywords'],
                            'description': row['description']
                        })

                    # NEW: Generate embeddings using optimized pipeline
                    logger.info("Generating embeddings with optimized pipeline...")
                    embeddings = await self.optimized_embedding_service.embed_documents_optimized(job_texts)

                    # Create FAISS index
                    self.index = faiss.IndexFlatIP(self.dimension)

                    # Add embeddings to index
                    embeddings_array = np.array(embeddings, dtype=np.float32)
                    faiss.normalize_L2(embeddings_array)
                    self.index.add(embeddings_array)

                    # Save index and metadata to disk
                    faiss.write_index(self.index, self.index_file)
                    with open(self.metadata_file, 'wb') as f:
                        pickle.dump(self.job_metadata, f)

                    elapsed_time = time.time() - start_time
                    throughput = len(job_texts) / elapsed_time
                    
                    logger.info(f"Built optimized FAISS index with {self.index.ntotal} jobs in {elapsed_time:.2f}s "
                               f"({throughput:.1f} jobs/sec) and saved to disk")
                    
                    # Get optimization stats
                    cache_stats = await self.optimized_embedding_service.get_cache_stats()
                    logger.info(f"Embedding cache: {cache_stats['cache_size']} entries, "
                               f"{cache_stats['hit_rate_percent']:.1f}% hit rate")
                    
                    self.is_loaded = True

                finally:
                    await conn.close()

            except Exception as e:
                logger.error(f"Failed to load jobs into FAISS: {e}")
                raise HTTPException(status_code=503, detail="Failed to initialize job search index")

    async def _generate_job_embeddings(self, job_texts: List[str], embedding_service=None) -> List[List[float]]:
        """
        Legacy method for backward compatibility - now uses optimized pipeline
        The embedding_service parameter is ignored in favor of optimized service
        """
        logger.info("Legacy method called - using optimized embedding pipeline")
        return await self.optimized_embedding_service.embed_documents_optimized(job_texts)

    async def add_new_jobs(self, new_job_texts: List[str], new_job_metadata: List[Dict]) -> None:
        """Add new jobs to existing index using optimized pipeline"""
        if not self.is_loaded:
            logger.warning("Index not loaded, cannot add jobs")
            return
        
        logger.info(f"Adding {len(new_job_texts)} new jobs to index with optimized pipeline")
        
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
            
            logger.info(f"Successfully added {len(new_job_texts)} jobs to index")
            
        except Exception as e:
            logger.error(f"Failed to add new jobs: {e}")
            raise

    async def get_optimization_stats(self) -> Dict[str, any]:
        """Get performance statistics from optimized pipeline"""
        try:
            cache_stats = await self.optimized_embedding_service.get_cache_stats()
            
            return {
                "faiss_index_size": self.index.ntotal if self.index else 0,
                "embedding_cache_stats": cache_stats,
                "is_loaded": self.is_loaded,
                "dimension": self.dimension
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

    async def search_similar_jobs(self, query_embedding: List[float], top_k: int = 10) -> List[Dict]:
        """Search for similar jobs using FAISS"""
        if not self.is_loaded or self.index is None:
            raise HTTPException(status_code=503, detail="Job search index not available")

        try:
            # Normalize query vector
            query_vector = np.array([query_embedding], dtype=np.float32)
            faiss.normalize_L2(query_vector)

            # Search
            similarities, indices = self.index.search(query_vector, min(top_k, self.index.ntotal))

            # Prepare results
            results = []
            for i, (similarity, idx) in enumerate(zip(similarities[0], indices[0])):
                if idx >= 0 and float(similarity) > 0.4:
                    job_data = self.job_metadata[idx].copy()
                    job_data['similarity'] = float(similarity)
                    results.append(job_data)

            logger.info(f"FAISS search: found {len(indices[0])} total results, {len(results)} passed similarity threshold (>0.2)")
            logger.info(f"Top similarity scores: {similarities[0][:min(10, len(similarities[0]))].tolist()}")
            return results

        except Exception as e:
            logger.error(f"FAISS search failed: {e}")
            raise HTTPException(status_code=500, detail="Job search failed")
