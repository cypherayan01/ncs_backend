#!/usr/bin/env python3
"""
Index Rebuild Script
===================

Use this script to rebuild your FAISS index offline, so your application
starts instantly with the pre-built index.

Usage:
    python rebuild_index_script.py [--force] [--stats]
"""

import asyncio
import argparse
import logging
import time
import os
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


async def rebuild_index(force_rebuild: bool = False, show_stats: bool = True):
    """Rebuild FAISS index offline"""
    
    try:
        from services.vector_store import FAISSVectorStore
        
        logger.info("🚀 Starting index rebuild...")
        start_time = time.time()
        
        # Create vector store
        vector_store = FAISSVectorStore()
        
        # Check current status
        index_exists = os.path.exists("faiss_job_index.bin")
        metadata_exists = os.path.exists("job_metadata.pkl")
        
        if index_exists and metadata_exists and not force_rebuild:
            logger.info("📁 Index files already exist. Use --force to rebuild anyway.")
            
            # Load existing index to show stats
            await vector_store.load_jobs_from_db(force_reload=False)
            
        else:
            if force_rebuild:
                logger.info("🔄 Force rebuild requested")
            else:
                logger.info("📝 No index found, building from scratch")
            
            # Rebuild index
            await vector_store.load_jobs_from_db(force_reload=True)
        
        # Show statistics
        if show_stats:
            stats = await vector_store.get_optimization_stats()
            cache_stats = stats.get('embedding_cache_stats', {})
            
            build_time = time.time() - start_time
            
            logger.info(f"""
📊 INDEX REBUILD COMPLETE
========================
✅ Total Jobs Indexed: {stats.get('faiss_index_size', 0)}
⏱️  Build Time: {build_time:.2f} seconds ({build_time/60:.1f} minutes)
🎯 Index Dimension: {stats.get('dimension', 'unknown')}
💾 Cache Size: {cache_stats.get('cache_size', 0)} embeddings
📈 Cache Hit Rate: {cache_stats.get('hit_rate_percent', 0):.1f}%

📁 Generated Files:
- faiss_job_index.bin ({Path('faiss_job_index.bin').stat().st_size / 1024 / 1024:.1f} MB)
- job_metadata.pkl ({Path('job_metadata.pkl').stat().st_size / 1024:.1f} KB)
- optimized_embeddings_cache.pkl ({Path('optimized_embeddings_cache.pkl').stat().st_size / 1024 / 1024:.1f} MB if Path('optimized_embeddings_cache.pkl').exists() else 0.0:.1f} MB)

🚀 Your application will now start instantly!
            """)
        
        # Cleanup
        await vector_store.cleanup()
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Rebuild failed: {e}")
        return False


async def check_database_records():
    """Check how many records are in the database"""
    try:
        import asyncpg
        from config.database import DB_CONFIG
        
        conn = await asyncpg.connect(**DB_CONFIG)
        try:
            count = await conn.fetchval("""
                SELECT COUNT(*) 
                FROM vacancies_summary
                WHERE (keywords IS NOT NULL AND keywords != '')
                   OR (description IS NOT NULL AND description != '')
            """)
            
            logger.info(f"📊 Database contains {count} job records ready for indexing")
            return count
            
        finally:
            await conn.close()
            
    except Exception as e:
        logger.error(f"❌ Failed to check database: {e}")
        return None


async def estimate_rebuild_time(record_count: int):
    """Estimate rebuild time based on record count"""
    # Based on optimization: ~50-100 records/second depending on cache hits
    base_throughput = 75  # records/second (conservative estimate)
    
    estimated_seconds = record_count / base_throughput
    estimated_minutes = estimated_seconds / 60
    
    logger.info(f"⏱️  Estimated rebuild time: {estimated_minutes:.1f} minutes for {record_count} records")


async def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Rebuild FAISS index offline')
    parser.add_argument('--force', action='store_true', 
                       help='Force rebuild even if index exists')
    parser.add_argument('--stats', action='store_true', default=True,
                       help='Show detailed statistics')
    parser.add_argument('--check-db', action='store_true',
                       help='Only check database record count')
    
    args = parser.parse_args()
    
    print("🏗️  FAISS INDEX REBUILD TOOL")
    print("=" * 40)
    
    # Check database first
    record_count = await check_database_records()
    if record_count:
        await estimate_rebuild_time(record_count)
    
    if args.check_db:
        return
    
    # Perform rebuild
    success = await rebuild_index(args.force, args.stats)
    
    if success:
        print("\n✅ Index rebuild completed successfully!")
        print("\n🚀 Next steps:")
        print("   uvicorn app:app --host 0.0.0.0 --port 8000")
        print("   (Your app will start instantly with the pre-built index)")
    else:
        print("\n❌ Rebuild failed. Check logs for errors.")
        exit(1)


if __name__ == "__main__":
    asyncio.run(main())