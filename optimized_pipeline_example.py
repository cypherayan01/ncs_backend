"""
Complete Example: Optimized Embedding Pipeline Integration
=========================================================

This example shows how to integrate the optimized embedding pipeline
into your existing codebase with minimal changes.

Demonstrates:
1. Drop-in replacement for existing vector store
2. Processing 10k+ records efficiently
3. Monitoring performance and rate limits
4. Error handling and recovery
"""

import asyncio
import logging
import time
from typing import List, Dict, Any

# Your existing imports
from config.database import DB_CONFIG

# NEW: Import optimized components
from services.optimized_vector_store_adapter import create_optimized_vector_store
from services.optimized_embedding_pipeline import create_ingestion_pipeline

# Configure logging to see optimization details
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


async def example_complete_pipeline():
    """
    Complete example showing how to process 10k records with optimization
    """
    logger.info("=== Starting Optimized Pipeline Example ===")
    
    # Step 1: Create optimized vector store (drop-in replacement)
    vector_store = create_optimized_vector_store(dimension=1536)
    
    try:
        # Step 2: Load/rebuild index with optimization
        logger.info("Building optimized index...")
        start_time = time.time()
        
        await vector_store.load_jobs_from_db(force_reload=True)
        
        build_time = time.time() - start_time
        logger.info(f"Index built in {build_time:.2f} seconds")
        
        # Step 3: Get optimization statistics
        stats = await vector_store.get_optimization_stats()
        logger.info(f"Optimization Stats: {stats}")
        
        # Step 4: Test search functionality (same as before!)
        logger.info("Testing search functionality...")
        
        # Get embedding for a test query
        embedding_service = vector_store.optimized_embedding_service
        query_embedding = await embedding_service.embed_query("software engineer python")
        
        # Search (exact same interface as before)
        results = await vector_store.search_similar_jobs(query_embedding, top_k=5)
        
        logger.info(f"Found {len(results)} similar jobs")
        for i, job in enumerate(results):
            logger.info(f"  {i+1}. {job['title']} (similarity: {job['similarity']:.3f})")
        
        # Step 5: Performance monitoring
        cache_stats = await embedding_service.get_cache_stats()
        logger.info(f"Cache Performance: {cache_stats}")
        
        return {
            "status": "success",
            "build_time": build_time,
            "index_size": stats["faiss_index_size"],
            "cache_hit_rate": cache_stats["hit_rate_percent"]
        }
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        return {"status": "error", "error": str(e)}
    
    finally:
        # Always cleanup
        await vector_store.cleanup()


async def example_incremental_updates():
    """
    Example showing how to add new jobs incrementally
    """
    logger.info("=== Incremental Update Example ===")
    
    vector_store = create_optimized_vector_store(dimension=1536)
    
    try:
        # Load existing index
        await vector_store.load_jobs_from_db(force_reload=False)
        
        # Simulate new job data
        new_jobs = [
            "Senior Python Developer with FastAPI experience",
            "Machine Learning Engineer specializing in NLP",
            "DevOps Engineer with Kubernetes expertise"
        ]
        
        new_metadata = [
            {"ncspjobid": 99001, "title": "Senior Python Developer", "keywords": "python fastapi", "description": "..."},
            {"ncspjobid": 99002, "title": "ML Engineer", "keywords": "machine learning nlp", "description": "..."},
            {"ncspjobid": 99003, "title": "DevOps Engineer", "keywords": "kubernetes docker", "description": "..."}
        ]
        
        # Add new jobs using optimized pipeline
        logger.info(f"Adding {len(new_jobs)} new jobs...")
        await vector_store.add_new_jobs(new_jobs, new_metadata)
        
        logger.info("Incremental update completed successfully")
        
    finally:
        await vector_store.cleanup()


async def example_database_integration():
    """
    Example showing direct database integration
    """
    logger.info("=== Database Integration Example ===")
    
    # Create ingestion pipeline
    pipeline = create_ingestion_pipeline()
    
    try:
        # Define database fetch function (customize for your DB schema)
        async def fetch_all_jobs():
            import asyncpg
            conn = await asyncpg.connect(**DB_CONFIG)
            try:
                rows = await conn.fetch("""
                    SELECT ncspjobid, title, keywords, description
                    FROM vacancies_summary
                    WHERE (keywords IS NOT NULL AND keywords != '')
                       OR (description IS NOT NULL AND description != '')
                    ORDER BY ncspjobid
                    LIMIT 1000;  -- Start with smaller batch for testing
                """)
                return [dict(row) for row in rows]
            finally:
                await conn.close()
        
        # Define text extraction function (customize for your needs)
        def extract_job_text(record):
            parts = []
            if record.get('title'):
                parts.append(record['title'])
            if record.get('keywords'):
                parts.append(record['keywords'])
            if record.get('description'):
                desc = record['description'][:500] if record['description'] else ""
                if desc:
                    parts.append(desc)
            return " ".join(parts)
        
        # Run database ingestion
        result = await pipeline.ingest_from_database_query(
            db_fetch_function=fetch_all_jobs,
            text_extractor_function=extract_job_text,
            batch_size=500
        )
        
        logger.info(f"Database ingestion result: {result}")
        
    finally:
        await pipeline.cleanup()


async def example_migration_from_existing():
    """
    Example showing how to migrate from existing FAISSVectorStore
    """
    logger.info("=== Migration Example ===")
    
    # BEFORE: Your existing code probably looks like this
    # from services.vector_store import FAISSVectorStore
    # vector_store = FAISSVectorStore(dimension=1536)
    
    # AFTER: Just change the import and creation
    vector_store = create_optimized_vector_store(dimension=1536)
    
    try:
        # Everything else stays the same!
        await vector_store.load_jobs_from_db(force_reload=False)
        
        # Your existing search code works unchanged
        embedding_service = vector_store.optimized_embedding_service  # This is new
        query_embedding = await embedding_service.embed_query("data scientist")
        
        # Same search interface
        results = await vector_store.search_similar_jobs(query_embedding, top_k=10)
        
        # Same result format - all your downstream processing unchanged!
        for job in results:
            ncsp_id = job['ncspjobid']  # Same field names
            title = job['title']        # Same field names
            similarity = job['similarity']  # Same field names
            # Your existing job processing logic here...
        
        logger.info(f"Migration successful - processed {len(results)} results with same interface")
        
    finally:
        await vector_store.cleanup()


async def example_performance_monitoring():
    """
    Example showing performance monitoring and tuning
    """
    logger.info("=== Performance Monitoring Example ===")
    
    vector_store = create_optimized_vector_store(dimension=1536)
    
    try:
        # Monitor during index building
        start_time = time.time()
        await vector_store.load_jobs_from_db(force_reload=True)
        build_time = time.time() - start_time
        
        # Get detailed performance stats
        stats = await vector_store.get_optimization_stats()
        
        # Performance analysis
        cache_stats = stats['embedding_cache_stats']
        total_jobs = stats['faiss_index_size']
        
        logger.info(f"""
        Performance Report:
        ==================
        Total Jobs Indexed: {total_jobs}
        Index Build Time: {build_time:.2f} seconds
        Throughput: {total_jobs / build_time:.1f} jobs/second
        
        Cache Performance:
        Cache Size: {cache_stats['cache_size']} embeddings
        Cache Hit Rate: {cache_stats['hit_rate_percent']:.1f}%
        Cache Hits: {cache_stats['cache_hits']}
        Cache Misses: {cache_stats['cache_misses']}
        
        Recommendations:
        {'✅ Performance looks good!' if cache_stats['hit_rate_percent'] > 20 else '⚠️  Consider running multiple times to build cache'}
        {'✅ Build speed optimal' if total_jobs / build_time > 10 else '⚠️  Consider adjusting EMBED_CONCURRENCY'}
        """)
        
    finally:
        await vector_store.cleanup()


async def main():
    """
    Run all examples
    """
    print("🚀 Optimized Embedding Pipeline Examples")
    print("=" * 50)
    
    examples = [
        ("Complete Pipeline", example_complete_pipeline),
        ("Incremental Updates", example_incremental_updates), 
        ("Database Integration", example_database_integration),
        ("Migration Demo", example_migration_from_existing),
        ("Performance Monitoring", example_performance_monitoring)
    ]
    
    for name, example_func in examples:
        print(f"\n🔹 Running: {name}")
        try:
            result = await example_func()
            if isinstance(result, dict) and result.get("status") == "success":
                print(f"✅ {name} completed successfully")
                if "build_time" in result:
                    print(f"   Build time: {result['build_time']:.2f}s")
                if "cache_hit_rate" in result:
                    print(f"   Cache hit rate: {result['cache_hit_rate']:.1f}%")
            else:
                print(f"✅ {name} completed")
        except Exception as e:
            print(f"❌ {name} failed: {e}")
        
        print("-" * 30)


if __name__ == "__main__":
    asyncio.run(main())