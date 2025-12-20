#!/usr/bin/env python3
"""
Demo script showing optimized hybrid search with caching
Demonstrates how BM25 and HNSW indices are now cached for faster startup
"""

import asyncio
import time
import logging
import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from services.hybrid_search_service import HybridSearchService
from services.optimized_embedding_pipeline import OptimizedEmbeddingService

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def demo_optimized_search():
    """Demonstrate the optimized hybrid search with caching"""
    
    print("🚀 Optimized Hybrid Search Demo")
    print("=" * 40)
    
    # Initialize services
    embedding_service = OptimizedEmbeddingService()
    await embedding_service.initialize()
    
    hybrid_service = HybridSearchService(embedding_service=embedding_service)
    
    print("\n1. Loading indices (with intelligent caching)...")
    start_time = time.time()
    
    # This will either load from cache (fast) or build new indices (slower)
    await hybrid_service.initialize_hybrid_index()
    
    load_time = time.time() - start_time
    print(f"   ✅ Indices loaded in {load_time:.2f}s")
    
    # Show cache info
    cache_info = hybrid_service.get_cache_info()
    if 'created_at' in cache_info:
        print(f"   📅 Cache created: {cache_info['created_at']}")
        print(f"   📊 Cached jobs: {cache_info.get('job_count', 0)}")
        
        total_size = (cache_info.get('bm25_index_size_mb', 0) + 
                     cache_info.get('hnsw_index_size_mb', 0) + 
                     cache_info.get('metadata_size_mb', 0))
        print(f"   💾 Cache size: {total_size:.2f} MB")
    else:
        print("   📝 New indices built and cached for next time")
    
    print("\n2. Performing sample searches...")
    
    # Sample queries to test both keyword and semantic search
    queries = [
        "Python machine learning engineer",
        "Senior software developer with React experience", 
        "Data scientist with deep learning background",
        "DevOps engineer AWS Kubernetes",
        "Full stack developer"
    ]
    
    for i, query in enumerate(queries, 1):
        print(f"\n   Query {i}: '{query}'")
        
        start_time = time.time()
        results = await hybrid_service.hybrid_search(query, top_k=3)
        search_time = time.time() - start_time
        
        print(f"   ⏱️  Search time: {search_time:.3f}s")
        print(f"   📋 Results: {len(results)} jobs found")
        
        # Show top result
        if results:
            top_result = results[0]
            print(f"   🥇 Top match: {top_result.title}")
            print(f"      Score: {top_result.combined_score:.3f} (BM25: {top_result.bm25_score:.3f}, Dense: {top_result.dense_score:.3f})")
    
    print(f"\n3. Performance stats...")
    stats = hybrid_service.get_search_stats()
    
    print(f"   📊 Total indexed jobs: {stats['total_jobs']}")
    print(f"   🔧 BM25 index: {'✅ Loaded' if stats['bm25_loaded'] else '❌ Not loaded'}")
    print(f"   🔍 HNSW index: {'✅ Loaded' if stats['hnsw_loaded'] else '❌ Not loaded'}")
    print(f"   📏 Embedding dimension: {stats['embedding_dim']}")
    
    print(f"\n🎯 Key Benefits of Optimization:")
    print(f"   ⚡ Indices are cached after first build")
    print(f"   🔄 Automatic cache validation prevents stale data")
    print(f"   📈 Subsequent startups are much faster")
    print(f"   💾 Cache expires automatically after {hybrid_service.cache_expiry_days} days")
    print(f"   🧠 Smart fingerprinting detects database changes")
    
    # Cleanup
    await embedding_service.stop_workers()
    
    print(f"\n✅ Demo completed successfully!")


async def show_cache_management():
    """Show cache management capabilities"""
    print(f"\n" + "="*40)
    print("🗂️  Cache Management Demo")
    print("="*40)
    
    embedding_service = OptimizedEmbeddingService() 
    await embedding_service.initialize()
    
    hybrid_service = HybridSearchService(embedding_service=embedding_service)
    
    print("\n📊 Current cache status:")
    cache_info = hybrid_service.get_cache_info()
    
    if cache_info and 'created_at' in cache_info:
        print(f"   ✅ Cache exists")
        print(f"   📅 Created: {cache_info['created_at']}")
        print(f"   📊 Jobs: {cache_info.get('job_count', 0)}")
        print(f"   💾 Size: {cache_info.get('bm25_index_size_mb', 0) + cache_info.get('hnsw_index_size_mb', 0):.2f} MB")
        
        # Test cache validation
        is_valid = await hybrid_service._is_cache_valid()
        print(f"   🔍 Cache valid: {'✅ Yes' if is_valid else '❌ No'}")
        
    else:
        print("   📝 No cache exists yet")
    
    print(f"\n🛠️  Available cache operations:")
    print(f"   • hybrid_service.clear_cache() - Clear all cached indices")
    print(f"   • hybrid_service.get_cache_info() - Get cache details")
    print(f"   • initialize_hybrid_index(force_rebuild=True) - Force rebuild")
    
    await embedding_service.stop_workers()


async def main():
    """Main demo function"""
    try:
        await demo_optimized_search()
        await show_cache_management()
        
    except KeyboardInterrupt:
        print("\n🛑 Demo interrupted by user")
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())