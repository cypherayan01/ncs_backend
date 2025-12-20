import os
import logging
import asyncio
from typing import List, Union
import hashlib
import pickle
from functools import lru_cache

from openai import AsyncAzureOpenAI
import numpy as np

logger = logging.getLogger(__name__)


class AzureEmbeddingService:
    """Azure OpenAI embedding service for high-quality embeddings"""
    
    def __init__(self):
        # Initialize Azure OpenAI client
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        if endpoint and not endpoint.endswith('/'):
            endpoint = endpoint + '/'

        self.client = AsyncAzureOpenAI(
            api_key=os.getenv('AZURE_OPENAI_API_KEY'),
            api_version=os.getenv('AZURE_OPENAI_VERSION', '2023-05-15'),
            azure_endpoint=endpoint
        )
        # self.client = AsyncOpenAI(
        #     api_key=os.getenv('AZURE_OPENAI_API_KEY'),
        #     api_version=os.getenv('AZURE_OPENAI_VERSION', '2023-05-15'),
        #     azure_endpoint=os.getenv('AZURE_OPENAI_ENDPOINT')
        # )
        
        self.embedding_deployment = os.getenv('AZURE_EMBEDDING_DEPLOYMENT', 'text-embedding-ada-002')
        self.embedding_dimension = 1536  # Ada-002 embedding dimension
        
        # Simple cache for embeddings
        self.cache = {}
        self.cache_file = "azure_embeddings_cache.pkl"
        self._load_cache()
        
        logger.info(f"Initialized Azure embedding service with deployment: {self.embedding_deployment}")

    def _load_cache(self):
        """Load embedding cache from disk"""
        try:
            if os.path.exists(self.cache_file):
                with open(self.cache_file, 'rb') as f:
                    self.cache = pickle.load(f)
                logger.info(f"Loaded {len(self.cache)} cached embeddings")
        except Exception as e:
            logger.warning(f"Failed to load embedding cache: {e}")
            self.cache = {}

    def _save_cache(self):
        """Save embedding cache to disk"""
        try:
            with open(self.cache_file, 'wb') as f:
                pickle.dump(self.cache, f)
        except Exception as e:
            logger.warning(f"Failed to save embedding cache: {e}")

    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for text"""
        return hashlib.md5(text.encode()).hexdigest()

    async def get_embedding(self, text: Union[str, List[str]]) -> Union[List[float], List[List[float]]]:
        """Get embeddings from Azure OpenAI"""
        
        # Handle single text
        if isinstance(text, str):
            return await self._get_single_embedding(text)
        
        # Handle batch of texts
        return await self._get_batch_embeddings(text)

    async def _get_single_embedding(self, text: str) -> List[float]:
        """Get embedding for single text"""
        if not text or not text.strip():
            return [0.0] * self.embedding_dimension
        
        # Check cache first
        cache_key = self._get_cache_key(text)
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        try:
            # Clean and prepare text
            cleaned_text = self._clean_text(text)
            
            # Get embedding from Azure OpenAI (async call)
            response = await self.client.embeddings.create(
                model=self.embedding_deployment,
                input=cleaned_text
            )
            
            embedding = response.data[0].embedding
            
            # Cache the result
            self.cache[cache_key] = embedding
            
            # Periodically save cache
            if len(self.cache) % 100 == 0:
                self._save_cache()
            
            return embedding
            
        except Exception as e:
            logger.error(f"Failed to get embedding for text: {e}")
            # Return zero vector on error
            return [0.0] * self.embedding_dimension

    async def _get_batch_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for batch of texts"""
        if not texts:
            return []
        
        embeddings = []
        batch_size = 10  # Process in smaller batches to avoid rate limits
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_embeddings = []
            
            for text in batch:
                embedding = await self._get_single_embedding(text)
                batch_embeddings.append(embedding)
                
                # Add small delay to respect rate limits
                await asyncio.sleep(0.1)
            
            embeddings.extend(batch_embeddings)
            
            logger.info(f"Processed embedding batch {i//batch_size + 1}/{(len(texts) + batch_size - 1)//batch_size}")
        
        return embeddings

    def _clean_text(self, text: str) -> str:
        """Clean text for embedding"""
        if not text:
            return ""
        
        # Remove excessive whitespace
        cleaned = " ".join(text.split())
        
        # Truncate if too long (Azure OpenAI has token limits)
        max_chars = 6000  # Conservative limit
        if len(cleaned) > max_chars:
            cleaned = cleaned[:max_chars] + "..."
        
        return cleaned

    def get_embedding_dimension(self) -> int:
        """Get embedding dimension"""
        return self.embedding_dimension

    async def embed_documents(self, documents: List[str]) -> List[List[float]]:
        """Embed multiple documents (alias for batch embeddings)"""
        return await self._get_batch_embeddings(documents)

    async def embed_query(self, query: str) -> List[float]:
        """Embed a query (alias for single embedding)"""
        return await self._get_single_embedding(query)

    def compute_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """Compute cosine similarity between two embeddings"""
        try:
            # Convert to numpy arrays
            vec1 = np.array(embedding1)
            vec2 = np.array(embedding2)
            
            # Compute cosine similarity
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            return float(dot_product / (norm1 * norm2))
            
        except Exception as e:
            logger.error(f"Failed to compute similarity: {e}")
            return 0.0

    def find_most_similar(self, query_embedding: List[float], candidate_embeddings: List[List[float]], top_k: int = 5) -> List[tuple]:
        """Find most similar embeddings to query"""
        similarities = []
        
        for i, candidate_embedding in enumerate(candidate_embeddings):
            similarity = self.compute_similarity(query_embedding, candidate_embedding)
            similarities.append((i, similarity))
        
        # Sort by similarity (descending)
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        return similarities[:top_k]

    def __del__(self):
        """Save cache when service is destroyed"""
        if hasattr(self, 'cache') and self.cache:
            self._save_cache()


# Factory function to create embedding service based on configuration
def create_embedding_service():
    """Create appropriate embedding service based on configuration"""
    
    # Check if Azure OpenAI is configured
    azure_key = os.getenv('AZURE_OPENAI_API_KEY')
    azure_endpoint = os.getenv('AZURE_OPENAI_ENDPOINT')
    azure_deployment = os.getenv('AZURE_EMBEDDING_DEPLOYMENT')
    
    if azure_key and azure_endpoint and azure_deployment:
        logger.info("Using Azure OpenAI embedding service")
        return AzureEmbeddingService()
    else:
        logger.info("Falling back to local sentence transformer embedding service")
        from services.embedding_service import LocalEmbeddingService
        return LocalEmbeddingService()