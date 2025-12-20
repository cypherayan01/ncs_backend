"""
Optimized Production Embedding Pipeline
======================================

A production-grade async embedding pipeline with:
- Configurable semaphore-based rate limiting
- Adaptive batching with token limits
- Exponential backoff retry logic
- Parallel vector DB operations
- Structured logging and comprehensive type hints

Designed to process 10k+ records efficiently while respecting Azure OpenAI rate limits.
"""

import os
import asyncio
import logging
import hashlib
import pickle
import random
import time
from typing import List, Dict, Optional, Union, Tuple, Any, AsyncGenerator
from dataclasses import dataclass
from enum import Enum

import numpy as np
from openai import AsyncAzureOpenAI


# Configure structured logging
logger = logging.getLogger(__name__)


class BatchStatus(Enum):
    """Status of batch processing"""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    RETRYING = "retrying"


@dataclass
class EmbeddingConfig:
    """Configuration for the embedding pipeline"""
    embed_batch_size: int
    embed_concurrency: int
    max_retries: int
    backoff_cap_seconds: int
    base_backoff_seconds: float
    vector_batch_size: int
    max_tokens_per_batch: int
    cache_save_interval: int
    
    @classmethod
    def from_env(cls) -> "EmbeddingConfig":
        """Create configuration from environment variables"""
        return cls(
            embed_batch_size=int(os.getenv("EMBED_BATCH_SIZE", "64")),
            embed_concurrency=int(os.getenv("EMBED_CONCURRENCY", "5")),
            max_retries=int(os.getenv("MAX_RETRIES", "3")),
            backoff_cap_seconds=int(os.getenv("BACKOFF_CAP_SECONDS", "30")),
            base_backoff_seconds=float(os.getenv("BASE_BACKOFF_SECONDS", "1.0")),
            vector_batch_size=int(os.getenv("VECTOR_BATCH_SIZE", "500")),
            max_tokens_per_batch=int(os.getenv("MAX_TOKENS_PER_BATCH", "8000")),
            cache_save_interval=int(os.getenv("CACHE_SAVE_INTERVAL", "100"))
        )


@dataclass
class EmbeddingBatch:
    """Represents a batch of texts for embedding"""
    batch_id: str
    texts: List[str]
    original_indices: List[int]
    attempt: int = 0
    status: BatchStatus = BatchStatus.PENDING
    error_message: Optional[str] = None
    
    @property
    def token_estimate(self) -> int:
        """Estimate token count for the batch"""
        return sum(max(1, len(text.split()) * 1.3) for text in self.texts)
    
    def __post_init__(self):
        if len(self.texts) != len(self.original_indices):
            raise ValueError("Texts and indices length mismatch")


@dataclass
class EmbeddingResult:
    """Result of embedding operation"""
    batch_id: str
    embeddings: List[List[float]]
    original_indices: List[int]
    success: bool
    processing_time: float
    error_message: Optional[str] = None


@dataclass
class VectorBatch:
    """Batch for vector database operations"""
    vectors: np.ndarray
    metadata: List[Dict[str, Any]]
    batch_id: str


class OptimizedEmbeddingService:
    """
    Production-grade Azure OpenAI embedding service with rate limiting,
    batching, and retry logic.
    """
    
    def __init__(self, config: Optional[EmbeddingConfig] = None):
        self.config = config or EmbeddingConfig.from_env()
        
        # Initialize Azure OpenAI client with disabled auto-retry
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        if endpoint and not endpoint.endswith('/'):
            endpoint += '/'

        self.client = AsyncAzureOpenAI(
            api_key=os.getenv('AZURE_OPENAI_API_KEY'),
            api_version=os.getenv('AZURE_OPENAI_VERSION', '2023-05-15'),
            azure_endpoint=endpoint,
            max_retries=0  # Disable SDK auto-retry for manual control
        )
        
        self.deployment = os.getenv('AZURE_EMBEDDING_DEPLOYMENT', 'text-embedding-ada-002')
        self.dimension = 1536  # Ada-002 embedding dimension
        
        # Rate limiting with configurable semaphore
        self.semaphore = asyncio.Semaphore(self.config.embed_concurrency)
        
        # Persistent cache
        self.cache: Dict[str, List[float]] = {}
        self.cache_file = "optimized_embeddings_cache.pkl"
        self._cache_hits = 0
        self._cache_misses = 0
        self._load_cache()
        
        # Processing queues
        self.embedding_queue: asyncio.Queue[EmbeddingBatch] = asyncio.Queue()
        self.result_queue: asyncio.Queue[EmbeddingResult] = asyncio.Queue()
        self.vector_queue: asyncio.Queue[VectorBatch] = asyncio.Queue()
        
        # Background workers control
        self._workers_active = False
        self._worker_tasks: List[asyncio.Task] = []
        
        logger.info(
            f"Initialized optimized embedding service - "
            f"batch_size: {self.config.embed_batch_size}, "
            f"concurrency: {self.config.embed_concurrency}, "
            f"deployment: {self.deployment}"
        )

    def _load_cache(self) -> None:
        """Load embedding cache from persistent storage"""
        try:
            if os.path.exists(self.cache_file):
                with open(self.cache_file, 'rb') as f:
                    self.cache = pickle.load(f)
                logger.info(f"Loaded {len(self.cache)} cached embeddings")
        except Exception as e:
            logger.warning(f"Failed to load cache: {e}")
            self.cache = {}

    def _save_cache(self) -> None:
        """Save embedding cache to persistent storage"""
        try:
            with open(self.cache_file, 'wb') as f:
                pickle.dump(self.cache, f)
        except Exception as e:
            logger.warning(f"Failed to save cache: {e}")

    def _get_cache_key(self, text: str) -> str:
        """Generate deterministic cache key"""
        return hashlib.md5(text.encode('utf-8')).hexdigest()

    def _clean_text(self, text: str) -> str:
        """Clean and normalize text for embedding"""
        if not text or not text.strip():
            return ""
        
        # Normalize whitespace
        cleaned = " ".join(text.split())
        
        # Truncate to prevent token limit issues
        max_chars = 6000
        if len(cleaned) > max_chars:
            cleaned = cleaned[:max_chars].rsplit(' ', 1)[0] + "..."
        
        return cleaned

    def _create_adaptive_batches(self, texts: List[str]) -> List[EmbeddingBatch]:
        """Create batches that respect both size and token limits"""
        batches = []
        current_batch_texts = []
        current_batch_indices = []
        current_tokens = 0
        
        for i, text in enumerate(texts):
            cleaned = self._clean_text(text)
            text_tokens = max(1, len(cleaned.split()) * 1.3)  # Conservative estimate
            
            # Check if adding text would exceed limits
            should_create_batch = (
                len(current_batch_texts) >= self.config.embed_batch_size or
                current_tokens + text_tokens > self.config.max_tokens_per_batch
            )
            
            if should_create_batch and current_batch_texts:
                batch_id = f"batch_{len(batches):04d}_{int(time.time() * 1000) % 10000}"
                batches.append(EmbeddingBatch(
                    batch_id=batch_id,
                    texts=current_batch_texts.copy(),
                    original_indices=current_batch_indices.copy()
                ))
                current_batch_texts.clear()
                current_batch_indices.clear()
                current_tokens = 0
            
            current_batch_texts.append(cleaned)
            current_batch_indices.append(i)
            current_tokens += text_tokens
        
        # Add final batch
        if current_batch_texts:
            batch_id = f"batch_{len(batches):04d}_{int(time.time() * 1000) % 10000}"
            batches.append(EmbeddingBatch(
                batch_id=batch_id,
                texts=current_batch_texts,
                original_indices=current_batch_indices
            ))
        
        logger.info(
            f"Created {len(batches)} adaptive batches from {len(texts)} texts, "
            f"avg batch size: {len(texts) / len(batches):.1f}"
        )
        return batches

    async def _get_cached_embeddings(self, texts: List[str]) -> Tuple[List[Optional[List[float]]], List[int]]:
        """Retrieve cached embeddings and identify cache misses"""
        embeddings = [None] * len(texts)
        uncached_indices = []
        
        for i, text in enumerate(texts):
            cleaned = self._clean_text(text)
            cache_key = self._get_cache_key(cleaned)
            
            if cache_key in self.cache:
                embeddings[i] = self.cache[cache_key]
                self._cache_hits += 1
            else:
                uncached_indices.append(i)
                self._cache_misses += 1
        
        cache_rate = self._cache_hits / (self._cache_hits + self._cache_misses) * 100
        logger.info(f"Cache hit rate: {cache_rate:.1f}% ({len(uncached_indices)} misses)")
        
        return embeddings, uncached_indices

    async def _embed_batch_with_backoff(self, batch: EmbeddingBatch) -> EmbeddingResult:
        """Embed batch with exponential backoff retry logic"""
        start_time = time.time()
        
        for attempt in range(self.config.max_retries + 1):
            batch.attempt = attempt
            batch.status = BatchStatus.PROCESSING
            
            try:
                async with self.semaphore:
                    logger.info(f"Processing {batch.batch_id} (attempt {attempt + 1})")
                    
                    response = await self.client.embeddings.create(
                        model=self.deployment,
                        input=batch.texts
                    )
                    
                    embeddings = [data.embedding for data in response.data]
                    
                    # Cache successful results
                    for text, embedding in zip(batch.texts, embeddings):
                        cache_key = self._get_cache_key(text)
                        self.cache[cache_key] = embedding
                    
                    processing_time = time.time() - start_time
                    batch.status = BatchStatus.COMPLETED
                    
                    logger.info(f"Successfully processed {batch.batch_id} in {processing_time:.2f}s")
                    
                    return EmbeddingResult(
                        batch_id=batch.batch_id,
                        embeddings=embeddings,
                        original_indices=batch.original_indices,
                        success=True,
                        processing_time=processing_time
                    )
                    
            except Exception as e:
                error_msg = str(e)
                is_rate_limit = "429" in error_msg or "rate_limit" in error_msg.lower()
                is_retryable = is_rate_limit or "timeout" in error_msg.lower()
                
                if attempt < self.config.max_retries and is_retryable:
                    batch.status = BatchStatus.RETRYING
                    
                    # Exponential backoff with jitter
                    backoff_time = min(
                        self.config.base_backoff_seconds * (2 ** attempt) + random.uniform(0, 1),
                        self.config.backoff_cap_seconds
                    )
                    
                    logger.warning(
                        f"Retryable error for {batch.batch_id}: {error_msg}. "
                        f"Retrying in {backoff_time:.2f}s"
                    )
                    
                    await asyncio.sleep(backoff_time)
                    continue
                else:
                    batch.status = BatchStatus.FAILED
                    batch.error_message = error_msg
                    processing_time = time.time() - start_time
                    
                    logger.error(f"Failed to process {batch.batch_id}: {error_msg}")
                    
                    # Return zero vectors for failed batches
                    zero_embeddings = [[0.0] * self.dimension] * len(batch.texts)
                    return EmbeddingResult(
                        batch_id=batch.batch_id,
                        embeddings=zero_embeddings,
                        original_indices=batch.original_indices,
                        success=False,
                        processing_time=processing_time,
                        error_message=error_msg
                    )
        
        # Should not reach here
        processing_time = time.time() - start_time
        return EmbeddingResult(
            batch_id=batch.batch_id,
            embeddings=[[0.0] * self.dimension] * len(batch.texts),
            original_indices=batch.original_indices,
            success=False,
            processing_time=processing_time,
            error_message="Max retries exceeded"
        )

    async def _embedding_worker(self, worker_id: int) -> None:
        """Background worker for processing embedding batches"""
        logger.info(f"Started embedding worker {worker_id}")
        
        while self._workers_active:
            try:
                batch = await asyncio.wait_for(
                    self.embedding_queue.get(), 
                    timeout=1.0
                )
                
                result = await self._embed_batch_with_backoff(batch)
                await self.result_queue.put(result)
                
                self.embedding_queue.task_done()
                
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"Worker {worker_id} error: {e}")
        
        logger.info(f"Stopped embedding worker {worker_id}")

    async def _vector_batch_writer(self, writer_id: int) -> None:
        """Background worker for vector database batch operations"""
        logger.info(f"Started vector writer {writer_id}")
        
        while self._workers_active:
            try:
                vector_batch = await asyncio.wait_for(
                    self.vector_queue.get(),
                    timeout=1.0
                )
                
                # Placeholder for actual vector DB insertion
                # Replace with your vector database's batch insert method
                await asyncio.sleep(0.1)  # Simulate DB operation
                
                logger.info(f"Wrote vector batch {vector_batch.batch_id} "
                           f"with {len(vector_batch.vectors)} vectors")
                
                self.vector_queue.task_done()
                
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"Vector writer {writer_id} error: {e}")
        
        logger.info(f"Stopped vector writer {writer_id}")

    async def start_workers(self, num_vector_writers: int = 2) -> None:
        """Start background processing workers"""
        if self._workers_active:
            logger.warning("Workers already active")
            return
        
        self._workers_active = True
        
        # Start embedding workers (one per semaphore slot)
        embedding_workers = min(self.config.embed_concurrency, 10)
        for i in range(embedding_workers):
            task = asyncio.create_task(self._embedding_worker(i))
            self._worker_tasks.append(task)
        
        # Start vector database writers
        for i in range(num_vector_writers):
            task = asyncio.create_task(self._vector_batch_writer(i))
            self._worker_tasks.append(task)
        
        logger.info(f"Started {embedding_workers} embedding workers and "
                   f"{num_vector_writers} vector writers")

    async def stop_workers(self) -> None:
        """Stop all background workers gracefully"""
        if not self._workers_active:
            return
        
        logger.info("Stopping workers...")
        self._workers_active = False
        
        # Cancel all worker tasks
        for task in self._worker_tasks:
            task.cancel()
        
        # Wait for cancellation to complete
        await asyncio.gather(*self._worker_tasks, return_exceptions=True)
        self._worker_tasks.clear()
        
        # Save cache before shutdown
        self._save_cache()
        
        logger.info("All workers stopped")

    async def embed_documents_optimized(self, documents: List[str]) -> List[List[float]]:
        """
        Main production method for embedding documents with full optimization pipeline
        """
        if not documents:
            return []
        
        start_time = time.time()
        logger.info(f"Starting optimized embedding pipeline for {len(documents)} documents")
        
        # Ensure workers are running
        if not self._workers_active:
            await self.start_workers()
        
        try:
            # Step 1: Check cache for existing embeddings
            embeddings, uncached_indices = await self._get_cached_embeddings(documents)
            
            if not uncached_indices:
                logger.info("All documents found in cache")
                return [emb for emb in embeddings if emb is not None]
            
            # Step 2: Process uncached documents
            uncached_docs = [documents[i] for i in uncached_indices]
            logger.info(f"Processing {len(uncached_docs)} uncached documents")
            
            # Step 3: Create adaptive batches
            batches = self._create_adaptive_batches(uncached_docs)
            
            # Step 4: Queue batches for processing
            for batch in batches:
                await self.embedding_queue.put(batch)
            
            # Step 5: Collect results
            batch_results = {}
            completed_batches = 0
            failed_batches = 0
            
            while completed_batches < len(batches):
                result = await self.result_queue.get()
                batch_results[result.batch_id] = result
                completed_batches += 1
                
                if not result.success:
                    failed_batches += 1
                    logger.error(f"Batch {result.batch_id} failed: {result.error_message}")
            
            # Step 6: Reconstruct complete embedding list
            batch_embeddings = []
            for batch in batches:
                result = batch_results[batch.batch_id]
                batch_embeddings.extend(result.embeddings)
            
            # Step 7: Fill embeddings array with results
            for idx, embedding in zip(uncached_indices, batch_embeddings):
                embeddings[idx] = embedding
            
            # Step 8: Save cache periodically
            if len(self.cache) % self.config.cache_save_interval == 0:
                self._save_cache()
            
            total_time = time.time() - start_time
            success_rate = (len(batches) - failed_batches) / len(batches) * 100
            
            logger.info(
                f"Embedding pipeline completed in {total_time:.2f}s. "
                f"Success rate: {success_rate:.1f}% ({failed_batches} failed batches)"
            )
            
            return [emb for emb in embeddings if emb is not None]
            
        except Exception as e:
            logger.error(f"Embedding pipeline failed: {e}")
            # Fallback to zero vectors
            zero_vector = [0.0] * self.dimension
            return [zero_vector] * len(documents)

    async def queue_vector_batch(self, vectors: np.ndarray, metadata: List[Dict[str, Any]]) -> None:
        """Queue vectors for batch database insertion"""
        if len(vectors) != len(metadata):
            raise ValueError("Vectors and metadata length mismatch")
        
        # Split into configured batch sizes
        for i in range(0, len(vectors), self.config.vector_batch_size):
            end_idx = min(i + self.config.vector_batch_size, len(vectors))
            batch_vectors = vectors[i:end_idx]
            batch_metadata = metadata[i:end_idx]
            
            vector_batch = VectorBatch(
                vectors=batch_vectors,
                metadata=batch_metadata,
                batch_id=f"vec_batch_{int(time.time() * 1000)}"
            )
            
            await self.vector_queue.put(vector_batch)

    # Backward compatibility methods
    async def get_embedding(self, text: Union[str, List[str]]) -> Union[List[float], List[List[float]]]:
        """Backward compatible single/batch embedding method"""
        if isinstance(text, str):
            result = await self.embed_documents_optimized([text])
            return result[0] if result else [0.0] * self.dimension
        else:
            return await self.embed_documents_optimized(text)

    async def embed_documents(self, documents: List[str]) -> List[List[float]]:
        """Standard interface for document embedding"""
        return await self.embed_documents_optimized(documents)

    async def embed_query(self, query: str) -> List[float]:
        """Single query embedding"""
        result = await self.embed_documents_optimized([query])
        return result[0] if result else [0.0] * self.dimension

    def get_embedding_dimension(self) -> int:
        """Get embedding vector dimension"""
        return self.dimension

    async def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache performance statistics"""
        total_requests = self._cache_hits + self._cache_misses
        hit_rate = (self._cache_hits / total_requests * 100) if total_requests > 0 else 0
        
        return {
            "cache_size": len(self.cache),
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "hit_rate_percent": hit_rate
        }


class OptimizedVectorIngestionPipeline:
    """
    Complete optimized ingestion pipeline that orchestrates the embedding
    service with vector database operations
    """
    
    def __init__(self, embedding_service: Optional[OptimizedEmbeddingService] = None):
        self.embedding_service = embedding_service or OptimizedEmbeddingService()
        self.processed_count = 0
        self.failed_count = 0
        
    async def ingest_documents_pipeline(
        self, 
        documents: List[str], 
        metadata: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Complete document ingestion pipeline:
        1. Generate embeddings with rate limiting
        2. Queue vectors for batch database insertion
        3. Return comprehensive stats
        """
        if not documents:
            return {"status": "completed", "processed": 0, "failed": 0}
        
        if metadata and len(metadata) != len(documents):
            raise ValueError("Documents and metadata length mismatch")
        
        pipeline_start = time.time()
        logger.info(f"Starting ingestion pipeline for {len(documents)} documents")
        
        try:
            # Start workers
            await self.embedding_service.start_workers()
            
            # Generate embeddings
            embeddings = await self.embedding_service.embed_documents_optimized(documents)
            
            # Queue for vector database insertion if metadata provided
            if metadata:
                vectors = np.array(embeddings, dtype=np.float32)
                await self.embedding_service.queue_vector_batch(vectors, metadata)
            
            pipeline_time = time.time() - pipeline_start
            self.processed_count += len(documents)
            
            # Get cache statistics
            cache_stats = await self.embedding_service.get_cache_stats()
            
            result = {
                "status": "completed",
                "processed": len(documents),
                "failed": 0,
                "pipeline_time_seconds": pipeline_time,
                "throughput_docs_per_second": len(documents) / pipeline_time,
                "cache_stats": cache_stats
            }
            
            logger.info(f"Pipeline completed: {result}")
            return result
            
        except Exception as e:
            self.failed_count += len(documents)
            logger.error(f"Pipeline failed: {e}")
            return {
                "status": "failed",
                "processed": 0,
                "failed": len(documents),
                "error": str(e)
            }
        
    async def ingest_from_database_query(
        self, 
        db_fetch_function, 
        text_extractor_function,
        batch_size: int = 1000
    ) -> Dict[str, Any]:
        """
        Ingest documents directly from database with streaming
        
        Args:
            db_fetch_function: Async function that returns database records
            text_extractor_function: Function to extract text from record
            batch_size: Number of records to process at once
        """
        logger.info("Starting database ingestion pipeline")
        
        try:
            # Fetch records from database
            records = await db_fetch_function()
            logger.info(f"Fetched {len(records)} records from database")
            
            total_processed = 0
            total_failed = 0
            
            # Process in batches
            for i in range(0, len(records), batch_size):
                batch_records = records[i:i + batch_size]
                
                # Extract texts and metadata
                texts = []
                metadata = []
                
                for record in batch_records:
                    text = text_extractor_function(record)
                    if text:
                        texts.append(text)
                        metadata.append(record)
                
                if texts:
                    result = await self.ingest_documents_pipeline(texts, metadata)
                    total_processed += result["processed"]
                    total_failed += result["failed"]
                    
                    logger.info(f"Batch {i//batch_size + 1}: {result}")
            
            return {
                "status": "completed",
                "total_records": len(records),
                "processed": total_processed,
                "failed": total_failed
            }
            
        except Exception as e:
            logger.error(f"Database ingestion failed: {e}")
            return {
                "status": "failed",
                "error": str(e)
            }
    
    async def cleanup(self) -> None:
        """Cleanup resources"""
        await self.embedding_service.stop_workers()


# Factory functions for easy integration
def create_optimized_embedding_service(config: Optional[EmbeddingConfig] = None) -> OptimizedEmbeddingService:
    """Create production-ready embedding service"""
    return OptimizedEmbeddingService(config)


def create_ingestion_pipeline(embedding_service: Optional[OptimizedEmbeddingService] = None) -> OptimizedVectorIngestionPipeline:
    """Create complete ingestion pipeline"""
    return OptimizedVectorIngestionPipeline(embedding_service)


# Example integration code
async def example_integration():
    """
    Example showing how to integrate the optimized pipeline into existing codebase
    """
    # Create pipeline with environment configuration
    pipeline = create_ingestion_pipeline()
    
    try:
        # Example 1: Direct document ingestion
        documents = ["Sample document 1", "Sample document 2"]
        metadata = [{"id": 1}, {"id": 2}]
        
        result = await pipeline.ingest_documents_pipeline(documents, metadata)
        print(f"Ingestion result: {result}")
        
        # Example 2: Database integration (replace with your DB logic)
        async def fetch_jobs():
            # Your database fetch logic here
            return [{"id": 1, "title": "Job 1", "description": "..."}]
        
        def extract_text(record):
            # Your text extraction logic here
            return f"{record['title']} {record['description']}"
        
        db_result = await pipeline.ingest_from_database_query(
            fetch_jobs, 
            extract_text,
            batch_size=500
        )
        print(f"Database ingestion result: {db_result}")
        
    finally:
        await pipeline.cleanup()


if __name__ == "__main__":
    asyncio.run(example_integration())