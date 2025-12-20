import os
import pickle
import logging
import asyncio
import threading
import hashlib
import json
from typing import List, Dict, Tuple, Optional, Any
from functools import lru_cache
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import hnswlib
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import asyncpg

from config.database import DB_CONFIG
from config.settings import embedding_executor

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Represents a search result with scores"""
    job_id: str
    title: str
    keywords: str
    description: str
    bm25_score: float
    dense_score: float
    combined_score: float
    rank: int


class QueryType:
    """Query type classifications for adaptive scoring"""
    KEYWORD_HEAVY = "keyword_heavy"  # Queries with specific technical terms
    SEMANTIC_HEAVY = "semantic_heavy"  # Queries with conceptual descriptions
    BALANCED = "balanced"  # Mixed queries


class HybridSearchService:
    """Production-level hybrid search combining BM25 and dense vector search"""
    
    def __init__(self, embedding_service=None):
        self.embedding_service = embedding_service
        self.bm25_index = None
        self.hnsw_index = None
        self.job_metadata = []
        self.job_texts = []
        self.tokenized_corpus = []
        self.is_loaded = False
        self._lock = threading.Lock()
        
        # Enhanced index files with versioning
        self.cache_dir = "hybrid_cache"
        self.bm25_file = os.path.join(self.cache_dir, "bm25_index.pkl")
        self.hnsw_file = os.path.join(self.cache_dir, "hnsw_index.bin")
        self.metadata_file = os.path.join(self.cache_dir, "hybrid_metadata.pkl")
        self.cache_info_file = os.path.join(self.cache_dir, "cache_info.json")
        
        # Create cache directory if it doesn't exist
        os.makedirs(self.cache_dir, exist_ok=True)
        
        # Configuration - dynamically determine embedding dimension
        self.embedding_dim = self._get_embedding_dimension()
        self.hnsw_ef_construction = 200
        self.hnsw_m = 16
        self.max_elements = 100000
        
        # Cache settings
        self.cache_expiry_days = 7  # Cache expires after 7 days
        self.min_data_threshold = 100  # Minimum number of jobs to cache

    def _get_embedding_dimension(self) -> int:
        """Get embedding dimension from the embedding service"""
        if self.embedding_service and hasattr(self.embedding_service, 'get_embedding_dimension'):
            return self.embedding_service.get_embedding_dimension()
        elif self.embedding_service and hasattr(self.embedding_service, 'embedding_dimension'):
            return self.embedding_service.embedding_dimension
        else:
            # Default for sentence transformers
            return 384

    async def _get_database_fingerprint(self) -> str:
        """Generate a fingerprint of database data for cache validation"""
        conn = await asyncpg.connect(**DB_CONFIG)
        try:
            # Get count and checksum of relevant data
            result = await conn.fetchrow("""
                SELECT 
                    COUNT(*) as job_count,
                    COALESCE(SUM(LENGTH(COALESCE(title, '') || COALESCE(keywords, '') || COALESCE(description, ''))), 0) as content_length
                FROM vacancies_summary
                WHERE (keywords IS NOT NULL AND keywords != '')
                   OR (description IS NOT NULL AND description != '')
                   OR (title IS NOT NULL AND title != '')
            """)
            
            # Create fingerprint from count and content length
            fingerprint_data = f"{result['job_count']}_{result['content_length']}"
            return hashlib.md5(fingerprint_data.encode()).hexdigest()
        finally:
            await conn.close()

    def _save_cache_info(self, job_count: int, fingerprint: str):
        """Save cache metadata for validation"""
        cache_info = {
            'created_at': datetime.now().isoformat(),
            'job_count': job_count,
            'database_fingerprint': fingerprint,
            'embedding_dim': self.embedding_dim,
            'version': '1.0'
        }
        
        with open(self.cache_info_file, 'w') as f:
            json.dump(cache_info, f, indent=2)
        
        logger.info(f"Saved cache info: {job_count} jobs, fingerprint: {fingerprint[:8]}...")

    def _load_cache_info(self) -> Optional[Dict]:
        """Load cache metadata"""
        try:
            if os.path.exists(self.cache_info_file):
                with open(self.cache_info_file, 'r') as f:
                    return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load cache info: {e}")
        return None

    async def _is_cache_valid(self) -> bool:
        """Check if cached indices are still valid"""
        try:
            # Check if all cache files exist
            required_files = [self.bm25_file, self.hnsw_file, self.metadata_file, self.cache_info_file]
            if not all(os.path.exists(f) for f in required_files):
                logger.info("Cache validation failed: Missing cache files")
                return False
            
            # Load cache info
            cache_info = self._load_cache_info()
            if not cache_info:
                logger.info("Cache validation failed: No cache info")
                return False
            
            # Check cache age
            created_at = datetime.fromisoformat(cache_info['created_at'])
            if datetime.now() - created_at > timedelta(days=self.cache_expiry_days):
                logger.info(f"Cache validation failed: Cache expired (age: {datetime.now() - created_at})")
                return False
            
            # Check embedding dimension compatibility
            if cache_info.get('embedding_dim') != self.embedding_dim:
                logger.info(f"Cache validation failed: Embedding dimension mismatch "
                           f"({cache_info.get('embedding_dim')} vs {self.embedding_dim})")
                return False
            
            # Check database fingerprint
            current_fingerprint = await self._get_database_fingerprint()
            cached_fingerprint = cache_info.get('database_fingerprint')
            
            if current_fingerprint != cached_fingerprint:
                logger.info(f"Cache validation failed: Database changed "
                           f"({cached_fingerprint[:8] if cached_fingerprint else 'none'} vs {current_fingerprint[:8]})")
                return False
            
            logger.info(f"Cache validation passed: {cache_info['job_count']} jobs, "
                       f"age: {datetime.now() - created_at}")
            return True
            
        except Exception as e:
            logger.warning(f"Cache validation error: {e}")
            return False

    async def initialize_hybrid_index(self, force_rebuild: bool = False):
        """Initialize both BM25 and HNSW indices with intelligent caching"""
        if self.is_loaded and not force_rebuild:
            logger.info("Hybrid search indices already loaded")
            return
            
        with self._lock:
            try:
                # Check cache validity first
                cache_valid = not force_rebuild and await self._is_cache_valid()
                
                # Try loading existing indices if cache is valid
                if cache_valid and self._load_existing_indices():
                    logger.info("Successfully loaded existing validated hybrid indices")
                    self.is_loaded = True
                    return
                    
                if not cache_valid:
                    logger.info("Cache validation failed, rebuilding indices...")
                else:
                    logger.info("Building new hybrid search indices...")
                    
                await self._build_hybrid_indices()
                self.is_loaded = True
                
            except Exception as e:
                logger.error(f"Failed to initialize hybrid indices: {e}")
                raise

    def _load_existing_indices(self) -> bool:
        """Load existing indices from disk"""
        try:
            if not (os.path.exists(self.bm25_file) and 
                   os.path.exists(self.hnsw_file) and 
                   os.path.exists(self.metadata_file)):
                return False
                
            # Load BM25 index
            with open(self.bm25_file, 'rb') as f:
                index_data = pickle.load(f)
                self.bm25_index = index_data['bm25_index']
                self.tokenized_corpus = index_data['tokenized_corpus']
                self.job_texts = index_data['job_texts']
            
            # Load HNSW index
            self.hnsw_index = hnswlib.Index(space='cosine', dim=self.embedding_dim)
            self.hnsw_index.load_index(self.hnsw_file)
            
            # Load metadata
            with open(self.metadata_file, 'rb') as f:
                self.job_metadata = pickle.load(f)
                
            logger.info(f"Loaded indices with {len(self.job_metadata)} jobs")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load existing indices: {e}")
            return False

    async def _build_hybrid_indices(self):
        """Build both BM25 and HNSW indices from database"""
        # Fetch jobs from database
        conn = await asyncpg.connect(**DB_CONFIG)
        try:
            rows = await conn.fetch("""
                SELECT ncspjobid, title, keywords, description
                FROM vacancies_summary
                WHERE (keywords IS NOT NULL AND keywords != '')
                   OR (description IS NOT NULL AND description != '')
                   OR (title IS NOT NULL AND title != '')
                ORDER BY ncspjobid;
            """)
            
            if not rows:
                logger.warning("No jobs found in database")
                return
                
            logger.info(f"Building indices for {len(rows)} jobs")
            
            # Prepare job data
            self.job_metadata = []
            self.job_texts = []
            
            for row in rows:
                # Combine text for indexing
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
                self.job_texts.append(job_text)
                
                self.job_metadata.append({
                    'ncspjobid': row['ncspjobid'],
                    'title': row['title'],
                    'keywords': row['keywords'],
                    'description': row['description']
                })
            
            # Build BM25 index
            await self._build_bm25_index()
            
            # Build HNSW index
            await self._build_hnsw_index()
            
            # Save indices with cache info
            fingerprint = await self._get_database_fingerprint()
            self._save_indices()
            self._save_cache_info(len(self.job_metadata), fingerprint)
            
            logger.info("Successfully built and saved hybrid indices")
            
        finally:
            await conn.close()

    async def _build_bm25_index(self):
        """Build BM25 index for keyword search"""
        logger.info("Building BM25 index...")
        
        # Tokenize corpus
        self.tokenized_corpus = []
        for text in self.job_texts:
            # Simple tokenization - can be enhanced
            tokens = text.lower().split()
            # Remove short tokens and clean
            tokens = [token.strip('.,!?;:"()[]{}') for token in tokens if len(token) > 2]
            self.tokenized_corpus.append(tokens)
        
        # Build BM25 index
        self.bm25_index = BM25Okapi(self.tokenized_corpus)
        logger.info(f"Built BM25 index with {len(self.tokenized_corpus)} documents")

    async def _build_hnsw_index(self):
        """Build HNSW index for dense vector search"""
        logger.info("Building HNSW index...")
        
        # Initialize HNSW index
        self.hnsw_index = hnswlib.Index(space='cosine', dim=self.embedding_dim)
        self.hnsw_index.init_index(
            max_elements=min(self.max_elements, len(self.job_texts) * 2),
            ef_construction=self.hnsw_ef_construction,
            M=self.hnsw_m
        )
        
        # Generate embeddings in batches
        embeddings = await self._generate_embeddings_batch(self.job_texts)
        
        # Add to HNSW index
        embeddings_array = np.array(embeddings, dtype=np.float32)
        labels = np.arange(len(embeddings))
        
        self.hnsw_index.add_items(embeddings_array, labels)
        self.hnsw_index.set_ef(50)  # Query time parameter
        
        logger.info(f"Built HNSW index with {len(embeddings)} vectors")

    async def _generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings in batches"""
        embeddings = []
        batch_size = 10
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            logger.info(f"Processing embedding batch {i//batch_size + 1}/{(len(texts) + batch_size - 1)//batch_size}")
            
            batch_embeddings = []
            for text in batch:
                try:
                    embedding = await self.embedding_service.get_embedding(text)
                    batch_embeddings.append(embedding)
                except Exception as e:
                    logger.error(f"Failed to generate embedding: {e}")
                    batch_embeddings.append([0.0] * self.embedding_dim)
            
            embeddings.extend(batch_embeddings)
            await asyncio.sleep(0.1)  # Rate limiting
            
        return embeddings

    def _save_indices(self):
        """Save indices to disk"""
        try:
            # Save BM25 index
            bm25_data = {
                'bm25_index': self.bm25_index,
                'tokenized_corpus': self.tokenized_corpus,
                'job_texts': self.job_texts
            }
            with open(self.bm25_file, 'wb') as f:
                pickle.dump(bm25_data, f)
            
            # Save HNSW index
            self.hnsw_index.save_index(self.hnsw_file)
            
            # Save metadata
            with open(self.metadata_file, 'wb') as f:
                pickle.dump(self.job_metadata, f)
                
            logger.info("Successfully saved all indices to disk")
            
        except Exception as e:
            logger.error(f"Failed to save indices: {e}")

    @lru_cache(maxsize=128)
    def _classify_query_type(self, query: str) -> str:
        """Classify query type for adaptive scoring"""
        query_lower = query.lower()
        
        # Technical keywords indicate keyword-heavy queries
        technical_terms = [
            'python', 'java', 'javascript', 'react', 'node', 'sql', 'aws',
            'docker', 'kubernetes', 'mongodb', 'postgresql', 'api', 'rest',
            'microservices', 'devops', 'ci/cd', 'git', 'linux', 'html', 'css'
        ]
        
        # Conceptual terms indicate semantic-heavy queries
        conceptual_terms = [
            'experience', 'background', 'knowledge', 'understanding', 'familiar',
            'skilled', 'expert', 'proficient', 'capable', 'responsible', 'manage'
        ]
        
        technical_count = sum(1 for term in technical_terms if term in query_lower)
        conceptual_count = sum(1 for term in conceptual_terms if term in query_lower)
        
        if technical_count > conceptual_count * 1.5:
            return QueryType.KEYWORD_HEAVY
        elif conceptual_count > technical_count * 1.5:
            return QueryType.SEMANTIC_HEAVY
        else:
            return QueryType.BALANCED

    async def hybrid_search(self, query: str, top_k: int = 50) -> List[SearchResult]:
        """Perform hybrid search combining BM25 and dense search"""
        if not self.is_loaded:
            raise ValueError("Hybrid search indices not loaded")
        
        # Generate query embedding
        query_embedding = await self.embedding_service.get_embedding(query)
        
        # Classify query type for adaptive scoring
        query_type = self._classify_query_type(query)
        
        # BM25 search
        bm25_scores = await self._bm25_search(query, top_k * 2)
        
        # Dense search
        dense_scores = await self._dense_search(query_embedding, top_k * 2)
        
        # Combine results
        combined_results = self._combine_search_results(
            bm25_scores, dense_scores, query_type, top_k
        )
        
        return combined_results

    async def _bm25_search(self, query: str, top_k: int) -> Dict[int, float]:
        """Perform BM25 keyword search"""
        # Tokenize query
        query_tokens = query.lower().split()
        query_tokens = [token.strip('.,!?;:"()[]{}') for token in query_tokens if len(token) > 2]
        
        # Get BM25 scores
        scores = self.bm25_index.get_scores(query_tokens)
        
        # Get top results
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        result_scores = {}
        for idx in top_indices:
            if scores[idx] > 0:  # Only include positive scores
                result_scores[idx] = float(scores[idx])
        
        logger.info(f"BM25 search found {len(result_scores)} results")
        return result_scores

    async def _dense_search(self, query_embedding: List[float], top_k: int) -> Dict[int, float]:
        """Perform dense vector search using HNSW"""
        query_vector = np.array([query_embedding], dtype=np.float32)
        
        # Search HNSW index
        labels, distances = self.hnsw_index.knn_query(query_vector, k=top_k)
        
        # Convert to similarity scores (cosine distance -> similarity)
        similarities = 1 - distances[0]
        
        result_scores = {}
        for idx, similarity in zip(labels[0], similarities):
            if similarity > 0.3:  # Similarity threshold
                result_scores[int(idx)] = float(similarity)
        
        logger.info(f"Dense search found {len(result_scores)} results")
        return result_scores

    def _combine_search_results(
        self, 
        bm25_scores: Dict[int, float], 
        dense_scores: Dict[int, float],
        query_type: str,
        top_k: int
    ) -> List[SearchResult]:
        """Combine BM25 and dense search results with adaptive weighting"""
        
        # Adaptive weights based on query type
        if query_type == QueryType.KEYWORD_HEAVY:
            bm25_weight = 0.7
            dense_weight = 0.3
        elif query_type == QueryType.SEMANTIC_HEAVY:
            bm25_weight = 0.3
            dense_weight = 0.7
        else:  # BALANCED
            bm25_weight = 0.5
            dense_weight = 0.5
        
        # Normalize scores
        max_bm25 = max(bm25_scores.values()) if bm25_scores else 1.0
        max_dense = max(dense_scores.values()) if dense_scores else 1.0
        
        # Combine scores
        all_job_indices = set(bm25_scores.keys()) | set(dense_scores.keys())
        combined_results = []
        
        for job_idx in all_job_indices:
            bm25_score = bm25_scores.get(job_idx, 0.0) / max_bm25
            dense_score = dense_scores.get(job_idx, 0.0) / max_dense
            
            combined_score = (bm25_weight * bm25_score) + (dense_weight * dense_score)
            
            if combined_score > 0.1:  # Minimum threshold
                job_metadata = self.job_metadata[job_idx]
                
                result = SearchResult(
                    job_id=job_metadata['ncspjobid'],
                    title=job_metadata['title'],
                    keywords=job_metadata['keywords'] or '',
                    description=job_metadata['description'] or '',
                    bm25_score=bm25_scores.get(job_idx, 0.0),
                    dense_score=dense_scores.get(job_idx, 0.0),
                    combined_score=combined_score,
                    rank=0  # Will be set after sorting
                )
                combined_results.append(result)
        
        # Sort by combined score and assign ranks
        combined_results.sort(key=lambda x: x.combined_score, reverse=True)
        
        for i, result in enumerate(combined_results[:top_k]):
            result.rank = i + 1
        
        logger.info(f"Combined search returned {len(combined_results[:top_k])} results")
        logger.info(f"Query type: {query_type}, BM25 weight: {bm25_weight}, Dense weight: {dense_weight}")
        
        return combined_results[:top_k]

    def clear_cache(self):
        """Clear all cached indices"""
        try:
            cache_files = [self.bm25_file, self.hnsw_file, self.metadata_file, self.cache_info_file]
            cleared_files = []
            
            for cache_file in cache_files:
                if os.path.exists(cache_file):
                    os.remove(cache_file)
                    cleared_files.append(os.path.basename(cache_file))
            
            if cleared_files:
                logger.info(f"Cleared cache files: {', '.join(cleared_files)}")
            else:
                logger.info("No cache files to clear")
                
            # Reset loaded state
            self.is_loaded = False
            self.bm25_index = None
            self.hnsw_index = None
            self.job_metadata = []
            self.job_texts = []
            self.tokenized_corpus = []
            
        except Exception as e:
            logger.error(f"Failed to clear cache: {e}")
            raise

    def get_cache_info(self) -> Dict[str, Any]:
        """Get detailed cache information"""
        cache_info = self._load_cache_info() or {}
        
        # Check file sizes
        file_sizes = {}
        cache_files = {
            'bm25_index': self.bm25_file,
            'hnsw_index': self.hnsw_file,
            'metadata': self.metadata_file,
            'cache_info': self.cache_info_file
        }
        
        for name, file_path in cache_files.items():
            if os.path.exists(file_path):
                file_sizes[f"{name}_size_mb"] = round(os.path.getsize(file_path) / (1024 * 1024), 2)
            else:
                file_sizes[f"{name}_size_mb"] = 0
        
        return {
            **cache_info,
            **file_sizes,
            'cache_directory': self.cache_dir,
            'cache_expiry_days': self.cache_expiry_days
        }

    def get_search_stats(self) -> Dict[str, Any]:
        """Get comprehensive search index statistics"""
        base_stats = {
            'total_jobs': len(self.job_metadata),
            'bm25_loaded': self.bm25_index is not None,
            'hnsw_loaded': self.hnsw_index is not None,
            'is_loaded': self.is_loaded,
            'embedding_dim': self.embedding_dim
        }
        
        # Add cache information
        cache_info = self.get_cache_info()
        
        return {
            **base_stats,
            'cache_info': cache_info
        }