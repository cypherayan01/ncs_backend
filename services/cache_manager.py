import time
import hashlib
import logging
from typing import Dict, Any, Optional, Tuple
from functools import wraps
from dataclasses import dataclass, asdict
import pickle
import asyncio
import threading

logger = logging.getLogger(__name__)


@dataclass
class CacheItem:
    """Cache item with metadata"""
    data: Any
    timestamp: float
    access_count: int
    ttl: float


class InMemoryCache:
    """Thread-safe in-memory cache with TTL and LRU eviction"""
    
    def __init__(self, max_size: int = 1000, default_ttl: float = 3600):
        self.max_size = max_size
        self.default_ttl = default_ttl
        self._cache: Dict[str, CacheItem] = {}
        self._lock = threading.RLock()
        self._access_order = {}  # For LRU
        
    def _generate_key(self, *args, **kwargs) -> str:
        """Generate cache key from arguments"""
        key_data = str(args) + str(sorted(kwargs.items()))
        return hashlib.md5(key_data.encode()).hexdigest()
    
    def _is_expired(self, item: CacheItem) -> bool:
        """Check if cache item is expired"""
        return time.time() - item.timestamp > item.ttl
    
    def _evict_expired(self):
        """Remove expired items"""
        current_time = time.time()
        expired_keys = [
            key for key, item in self._cache.items()
            if current_time - item.timestamp > item.ttl
        ]
        for key in expired_keys:
            del self._cache[key]
            self._access_order.pop(key, None)
    
    def _evict_lru(self):
        """Evict least recently used items if cache is full"""
        if len(self._cache) <= self.max_size:
            return
            
        # Sort by access time (oldest first)
        sorted_items = sorted(
            self._access_order.items(),
            key=lambda x: x[1]
        )
        
        # Remove oldest items
        items_to_remove = len(self._cache) - self.max_size + 1
        for i in range(items_to_remove):
            if i < len(sorted_items):
                key = sorted_items[i][0]
                self._cache.pop(key, None)
                self._access_order.pop(key, None)
    
    def get(self, key: str) -> Optional[Any]:
        """Get item from cache"""
        with self._lock:
            if key not in self._cache:
                return None
                
            item = self._cache[key]
            
            # Check if expired
            if self._is_expired(item):
                del self._cache[key]
                self._access_order.pop(key, None)
                return None
            
            # Update access info
            item.access_count += 1
            self._access_order[key] = time.time()
            
            return item.data
    
    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        """Set item in cache"""
        with self._lock:
            # Clean expired items
            self._evict_expired()
            
            # Evict LRU if needed
            self._evict_lru()
            
            # Add new item
            cache_item = CacheItem(
                data=value,
                timestamp=time.time(),
                access_count=1,
                ttl=ttl or self.default_ttl
            )
            
            self._cache[key] = cache_item
            self._access_order[key] = time.time()
    
    def delete(self, key: str) -> bool:
        """Delete item from cache"""
        with self._lock:
            if key in self._cache:
                del self._cache[key]
                self._access_order.pop(key, None)
                return True
            return False
    
    def clear(self) -> None:
        """Clear all cache"""
        with self._lock:
            self._cache.clear()
            self._access_order.clear()
    
    def stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        with self._lock:
            total_access = sum(item.access_count for item in self._cache.values())
            return {
                'size': len(self._cache),
                'max_size': self.max_size,
                'total_access_count': total_access,
                'keys': list(self._cache.keys())[:10]  # First 10 keys for debugging
            }


class CacheManager:
    """Centralized cache manager for different cache types"""
    
    def __init__(self):
        # Different caches for different types of data
        self.embedding_cache = InMemoryCache(max_size=2000, default_ttl=86400)  # 24 hours
        self.search_results_cache = InMemoryCache(max_size=500, default_ttl=3600)  # 1 hour
        self.skill_expansion_cache = InMemoryCache(max_size=1000, default_ttl=43200)  # 12 hours
        self.query_analysis_cache = InMemoryCache(max_size=800, default_ttl=7200)  # 2 hours
        self.job_metadata_cache = InMemoryCache(max_size=5000, default_ttl=21600)  # 6 hours
    
    def get_embedding(self, text: str) -> Optional[Any]:
        """Get cached embedding"""
        key = self.embedding_cache._generate_key(text)
        return self.embedding_cache.get(key)
    
    def set_embedding(self, text: str, embedding: Any) -> None:
        """Cache embedding"""
        key = self.embedding_cache._generate_key(text)
        self.embedding_cache.set(key, embedding)
    
    def get_search_results(self, query: str, params: Dict[str, Any]) -> Optional[Any]:
        """Get cached search results"""
        key = self.search_results_cache._generate_key(query, **params)
        return self.search_results_cache.get(key)
    
    def set_search_results(self, query: str, params: Dict[str, Any], results: Any) -> None:
        """Cache search results"""
        key = self.search_results_cache._generate_key(query, **params)
        self.search_results_cache.set(key, results)
    
    def get_skill_expansion(self, skills: Tuple[str, ...]) -> Optional[Any]:
        """Get cached skill expansion"""
        key = self.skill_expansion_cache._generate_key(skills)
        return self.skill_expansion_cache.get(key)
    
    def set_skill_expansion(self, skills: Tuple[str, ...], expansion: Any) -> None:
        """Cache skill expansion"""
        key = self.skill_expansion_cache._generate_key(skills)
        self.skill_expansion_cache.set(key, expansion)
    
    def get_query_analysis(self, query: str) -> Optional[Any]:
        """Get cached query analysis"""
        key = self.query_analysis_cache._generate_key(query)
        return self.query_analysis_cache.get(key)
    
    def set_query_analysis(self, query: str, analysis: Any) -> None:
        """Cache query analysis"""
        key = self.query_analysis_cache._generate_key(query)
        self.query_analysis_cache.set(key, analysis)
    
    def get_job_metadata(self, job_id: str) -> Optional[Any]:
        """Get cached job metadata"""
        return self.job_metadata_cache.get(job_id)
    
    def set_job_metadata(self, job_id: str, metadata: Any) -> None:
        """Cache job metadata"""
        self.job_metadata_cache.set(job_id, metadata)
    
    def clear_all(self) -> None:
        """Clear all caches"""
        self.embedding_cache.clear()
        self.search_results_cache.clear()
        self.skill_expansion_cache.clear()
        self.query_analysis_cache.clear()
        self.job_metadata_cache.clear()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics for all caches"""
        return {
            'embedding_cache': self.embedding_cache.stats(),
            'search_results_cache': self.search_results_cache.stats(),
            'skill_expansion_cache': self.skill_expansion_cache.stats(),
            'query_analysis_cache': self.query_analysis_cache.stats(),
            'job_metadata_cache': self.job_metadata_cache.stats()
        }


# Global cache manager instance
cache_manager = CacheManager()


def cached_embedding(ttl: float = 86400):
    """Decorator for caching embeddings"""
    def decorator(func):
        @wraps(func)
        async def wrapper(self, text, *args, **kwargs):
            # Check cache first
            cached_result = cache_manager.get_embedding(text)
            if cached_result is not None:
                logger.debug(f"Cache hit for embedding: {text[:50]}...")
                return cached_result
            
            # Generate embedding
            result = await func(self, text, *args, **kwargs)
            
            # Cache result
            cache_manager.set_embedding(text, result)
            logger.debug(f"Cached embedding for: {text[:50]}...")
            
            return result
        return wrapper
    return decorator


def cached_search_results(ttl: float = 3600):
    """Decorator for caching search results"""
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            # Extract query and relevant parameters for cache key
            query = kwargs.get('query', args[1] if len(args) > 1 else '')
            cache_params = {
                'top_k': kwargs.get('top_k', args[2] if len(args) > 2 else 10)
            }
            
            # Check cache
            cached_result = cache_manager.get_search_results(query, cache_params)
            if cached_result is not None:
                logger.debug(f"Cache hit for search: {query[:50]}...")
                return cached_result
            
            # Execute search
            result = await func(*args, **kwargs)
            
            # Cache result
            cache_manager.set_search_results(query, cache_params, result)
            logger.debug(f"Cached search results for: {query[:50]}...")
            
            return result
        return wrapper
    return decorator


def cached_skill_expansion(ttl: float = 43200):
    """Decorator for caching skill expansions"""
    def decorator(func):
        @wraps(func)
        async def wrapper(self, skills, *args, **kwargs):
            skills_tuple = tuple(sorted(skills)) if isinstance(skills, list) else (skills,)
            
            # Check cache
            cached_result = cache_manager.get_skill_expansion(skills_tuple)
            if cached_result is not None:
                logger.debug(f"Cache hit for skill expansion: {skills_tuple}")
                return cached_result
            
            # Generate expansion
            result = await func(self, skills, *args, **kwargs)
            
            # Cache result
            cache_manager.set_skill_expansion(skills_tuple, result)
            logger.debug(f"Cached skill expansion for: {skills_tuple}")
            
            return result
        return wrapper
    return decorator


def cached_query_analysis(ttl: float = 7200):
    """Decorator for caching query analysis"""
    def decorator(func):
        @wraps(func)
        async def wrapper(self, query, *args, **kwargs):
            # Check cache
            cached_result = cache_manager.get_query_analysis(query)
            if cached_result is not None:
                logger.debug(f"Cache hit for query analysis: {query[:50]}...")
                return cached_result
            
            # Analyze query
            result = await func(self, query, *args, **kwargs)
            
            # Cache result (convert to dict if it's a dataclass)
            cache_data = asdict(result) if hasattr(result, '__dataclass_fields__') else result
            cache_manager.set_query_analysis(query, cache_data)
            logger.debug(f"Cached query analysis for: {query[:50]}...")
            
            return result
        return wrapper
    return decorator


async def warm_up_cache():
    """Warm up cache with common queries and embeddings"""
    logger.info("Starting cache warm-up...")
    
    common_skills = [
        'python', 'java', 'javascript', 'react', 'node.js', 'sql',
        'aws', 'docker', 'machine learning', 'data analysis'
    ]
    
    # This would be called during application startup
    # For now, just log the intention
    logger.info(f"Would warm up cache with {len(common_skills)} common skills")
    
    # In a real implementation, you would:
    # 1. Generate embeddings for common skills
    # 2. Cache popular search results
    # 3. Pre-compute skill expansions
    
    logger.info("Cache warm-up completed")


# Utility functions
def clear_all_caches():
    """Clear all caches - useful for development/testing"""
    cache_manager.clear_all()
    logger.info("All caches cleared")


def get_cache_statistics():
    """Get cache statistics for monitoring"""
    return cache_manager.get_stats()