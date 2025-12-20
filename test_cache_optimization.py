#!/usr/bin/env python3
"""
Test script for optimized hybrid search caching
Tests BM25 and HNSW index caching performance improvements
"""

import asyncio
import time
import logging
import os
import sys
import json
from datetime import datetime

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import only what we need directly without the services init
from services.hybrid_search_service import HybridSearchService

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


async def test_cache_performance():
    """Test cache performance improvements"""
    print("🔧 Testing Hybrid Search Cache Optimization")
    print("=" * 50)
    
    try:
        # Create a mock embedding service for testing
        class MockEmbeddingService:
            def get_embedding_dimension(self):
                return 384
            
            async def get_embedding(self, text):
                # Return a mock embedding vector
                import numpy as np
                return np.random.random(384).tolist()
        
        # Initialize hybrid search service with mock
        embedding_service = MockEmbeddingService()
        hybrid_service = HybridSearchService(embedding_service=embedding_service)
        
        print("\n1. Testing initial index build (without cache)...")
        
        # Clear any existing cache to test fresh build
        try:
            hybrid_service.clear_cache()
            print("   ✓ Cleared existing cache")
        except Exception as e:
            print(f"   ⚠ Cache clear warning: {e}")
        
        # First build - should create cache
        start_time = time.time()
        await hybrid_service.initialize_hybrid_index(force_rebuild=True)
        initial_build_time = time.time() - start_time
        
        print(f"   ✓ Initial build completed in {initial_build_time:.2f}s")
        
        # Get cache info
        cache_info = hybrid_service.get_cache_info()
        print(f"   📊 Cache created: {cache_info.get('job_count', 0)} jobs")
        print(f"   📁 BM25 cache size: {cache_info.get('bm25_index_size_mb', 0):.2f} MB")
        print(f"   📁 HNSW cache size: {cache_info.get('hnsw_index_size_mb', 0):.2f} MB")
        
        print("\n2. Testing cached index load...")
        
        # Reset service to simulate fresh start
        hybrid_service.is_loaded = False
        hybrid_service.bm25_index = None
        hybrid_service.hnsw_index = None
        
        # Second load - should use cache
        start_time = time.time()
        await hybrid_service.initialize_hybrid_index(force_rebuild=False)
        cached_load_time = time.time() - start_time
        
        print(f"   ✓ Cached load completed in {cached_load_time:.2f}s")
        
        # Calculate improvement
        speedup = initial_build_time / cached_load_time if cached_load_time > 0 else float('inf')
        time_saved = initial_build_time - cached_load_time
        
        print(f"\n📈 Performance Improvement:")
        print(f"   ⚡ Speedup: {speedup:.1f}x faster")
        print(f"   ⏰ Time saved: {time_saved:.2f}s ({(time_saved/initial_build_time)*100:.1f}%)")
        
        print("\n3. Testing search functionality...")
        
        # Test search to ensure indices work correctly
        test_queries = [
            "python developer",
            "machine learning engineer",
            "senior software engineer"
        ]
        
        search_times = []
        for query in test_queries:
            start_time = time.time()
            results = await hybrid_service.hybrid_search(query, top_k=5)
            search_time = time.time() - start_time
            search_times.append(search_time)
            
            print(f"   🔍 '{query}': {len(results)} results in {search_time:.3f}s")
        
        avg_search_time = sum(search_times) / len(search_times)
        print(f"   📊 Average search time: {avg_search_time:.3f}s")
        
        print("\n4. Testing cache validation...")
        
        # Test cache validation
        cache_valid = await hybrid_service._is_cache_valid()
        print(f"   ✓ Cache validation: {'PASSED' if cache_valid else 'FAILED'}")
        
        if cache_valid:
            cache_info = hybrid_service._load_cache_info()
            if cache_info:
                created_at = datetime.fromisoformat(cache_info['created_at'])
                age = datetime.now() - created_at
                print(f"   📅 Cache age: {age}")
                print(f"   🔑 Database fingerprint: {cache_info.get('database_fingerprint', 'none')[:8]}...")
        
        print("\n5. Testing stats collection...")
        
        # Get comprehensive stats
        stats = hybrid_service.get_search_stats()
        
        print(f"   📊 Total jobs indexed: {stats.get('total_jobs', 0)}")
        print(f"   🤖 BM25 loaded: {stats.get('bm25_loaded', False)}")
        print(f"   🔍 HNSW loaded: {stats.get('hnsw_loaded', False)}")
        print(f"   📏 Embedding dimension: {stats.get('embedding_dim', 0)}")
        
        # Cache stats
        cache_stats = stats.get('cache_info', {})
        total_cache_size = sum([
            cache_stats.get('bm25_index_size_mb', 0),
            cache_stats.get('hnsw_index_size_mb', 0),
            cache_stats.get('metadata_size_mb', 0)
        ])
        print(f"   💾 Total cache size: {total_cache_size:.2f} MB")
        
        print("\n✅ All tests completed successfully!")
        print(f"🎯 Key benefit: Index loading is now {speedup:.1f}x faster with persistent caching")
        
        return {
            'initial_build_time': initial_build_time,
            'cached_load_time': cached_load_time,
            'speedup': speedup,
            'time_saved': time_saved,
            'avg_search_time': avg_search_time,
            'total_jobs': stats.get('total_jobs', 0),
            'total_cache_size_mb': total_cache_size
        }
        
    except Exception as e:
        logger.error(f"Test failed: {e}")
        raise
    finally:
        # Cleanup (mock service doesn't need cleanup)
        pass


async def main():
    """Main test function"""
    try:
        results = await test_cache_performance()
        
        print(f"\n" + "="*50)
        print("🎉 OPTIMIZATION SUMMARY")
        print("="*50)
        print(f"Initial build time: {results['initial_build_time']:.2f}s")
        print(f"Cached load time: {results['cached_load_time']:.2f}s")
        print(f"Performance improvement: {results['speedup']:.1f}x faster")
        print(f"Time saved per startup: {results['time_saved']:.2f}s")
        print(f"Jobs indexed: {results['total_jobs']}")
        print(f"Cache size: {results['total_cache_size_mb']:.2f} MB")
        print(f"Average search time: {results['avg_search_time']:.3f}s")
        
    except KeyboardInterrupt:
        print("\n🛑 Test interrupted by user")
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())