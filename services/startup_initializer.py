"""
Startup Initializer
==================

Consolidated service to initialize ALL indices and models during application startup.
This ensures that all required files are built in one go, and reused on subsequent startups.

Builds and manages:
- FAISS vector index (faiss_job_index.bin, job_metadata.pkl)
- BM25 index (bm25_index.pkl) 
- HNSW index (hnsw_index.bin)
- Hybrid metadata (hybrid_metadata.pkl)
- Skill taxonomy (skill_taxonomy.pkl)
- Sector classifier (sector_classifier.pkl)
- Skill vectorizer (skill_vectorizer.pkl)
"""

import os
import asyncio
import logging
import time
from typing import Dict, Any, Optional
from pathlib import Path

logger = logging.getLogger(__name__)


class StartupInitializer:
    """Consolidated initializer for all application indices and models"""
    
    def __init__(self, embedding_service, vector_store, production_search_service=None):
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.production_search_service = production_search_service
        
        # Define all index files that should be checked
        self.index_files = {
            "faiss_vector": {
                "files": ["faiss_job_index.bin", "job_metadata.pkl"],
                "description": "FAISS vector search index",
                "critical": True
            },
            "bm25_hybrid": {
                "files": ["bm25_index.pkl", "hnsw_index.bin", "hybrid_metadata.pkl"],
                "description": "BM25 + HNSW hybrid search indices",
                "critical": False
            },
            "skill_taxonomy": {
                "files": ["skill_taxonomy.pkl", "sector_classifier.pkl", "skill_vectorizer.pkl"],
                "description": "Skill taxonomy and classification models",
                "critical": False
            }
        }
    
    def check_index_status(self) -> Dict[str, Any]:
        """Check which indices exist and their status"""
        status = {}
        
        for index_name, config in self.index_files.items():
            files_exist = []
            files_missing = []
            total_size_mb = 0
            
            for filename in config["files"]:
                path = Path(filename)
                if path.exists():
                    size_mb = path.stat().st_size / 1024 / 1024
                    files_exist.append({
                        "name": filename,
                        "size_mb": round(size_mb, 2)
                    })
                    total_size_mb += size_mb
                else:
                    files_missing.append(filename)
            
            status[index_name] = {
                "description": config["description"],
                "critical": config["critical"],
                "all_exist": len(files_missing) == 0,
                "files_exist": files_exist,
                "files_missing": files_missing,
                "total_size_mb": round(total_size_mb, 2)
            }
        
        return status
    
    def needs_initialization(self, force_rebuild: bool = False) -> Dict[str, bool]:
        """Determine what needs to be initialized"""
        if force_rebuild:
            return {name: True for name in self.index_files.keys()}
        
        status = self.check_index_status()
        needs_init = {}
        
        for index_name, config in status.items():
            needs_init[index_name] = not config["all_exist"]
        
        return needs_init
    
    async def initialize_faiss_index(self, force_rebuild: bool = False) -> Dict[str, Any]:
        """Initialize FAISS vector index"""
        logger.info("🔄 Initializing FAISS vector index...")
        start_time = time.time()
        
        try:
            await self.vector_store.load_jobs_from_db(force_reload=force_rebuild)
            
            build_time = time.time() - start_time
            stats = await self.vector_store.get_optimization_stats()
            
            return {
                "status": "success",
                "build_time_seconds": build_time,
                "jobs_indexed": stats.get("faiss_index_size", 0),
                "cache_stats": stats.get("embedding_cache_stats", {})
            }
            
        except Exception as e:
            logger.error(f"❌ FAISS index initialization failed: {e}")
            return {"status": "failed", "error": str(e)}
    
    async def initialize_hybrid_indices(self, force_rebuild: bool = False) -> Dict[str, Any]:
        """Initialize BM25 and HNSW hybrid search indices"""
        if not self.production_search_service:
            logger.warning("⚠️ Production search service not available - skipping hybrid indices")
            return {"status": "skipped", "reason": "service_not_available"}
        
        logger.info("🔄 Initializing hybrid search indices (BM25 + HNSW)...")
        start_time = time.time()
        
        try:
            await self.production_search_service.hybrid_search.initialize_hybrid_index(force_rebuild)
            
            build_time = time.time() - start_time
            
            return {
                "status": "success",
                "build_time_seconds": build_time,
                "components": ["BM25", "HNSW", "metadata"]
            }
            
        except Exception as e:
            logger.error(f"❌ Hybrid indices initialization failed: {e}")
            return {"status": "failed", "error": str(e)}
    
    async def initialize_skill_taxonomy(self, force_rebuild: bool = False) -> Dict[str, Any]:
        """Initialize skill taxonomy and classification models"""
        if not self.production_search_service:
            logger.warning("⚠️ Production search service not available - skipping skill taxonomy")
            return {"status": "skipped", "reason": "service_not_available"}
        
        logger.info("🔄 Initializing skill taxonomy and classification...")
        start_time = time.time()
        
        try:
            await self.production_search_service.skill_taxonomy.initialize_and_train(force_rebuild)
            
            build_time = time.time() - start_time
            
            return {
                "status": "success", 
                "build_time_seconds": build_time,
                "components": ["skill_taxonomy", "sector_classifier", "vectorizer"]
            }
            
        except Exception as e:
            logger.error(f"❌ Skill taxonomy initialization failed: {e}")
            return {"status": "failed", "error": str(e)}
    
    async def initialize_cross_encoder(self) -> Dict[str, Any]:
        """Initialize cross encoder for reranking"""
        if not self.production_search_service:
            return {"status": "skipped", "reason": "service_not_available"}
        
        logger.info("🔄 Initializing cross encoder...")
        start_time = time.time()
        
        try:
            await self.production_search_service.cross_encoder.initialize()
            await self.production_search_service.cross_encoder.warm_up()
            
            init_time = time.time() - start_time
            
            return {
                "status": "success",
                "init_time_seconds": init_time,
                "model_warmed_up": True
            }
            
        except Exception as e:
            logger.error(f"❌ Cross encoder initialization failed: {e}")
            return {"status": "failed", "error": str(e)}
    
    async def full_initialization(self, force_rebuild: bool = False) -> Dict[str, Any]:
        """Perform complete initialization of all indices and models"""
        logger.info("🚀 Starting full application initialization...")
        total_start = time.time()
        
        # Check what needs initialization
        needs_init = self.needs_initialization(force_rebuild)
        initial_status = self.check_index_status()
        
        logger.info(f"📋 Initialization plan:")
        for index_name, needed in needs_init.items():
            status_emoji = "🔄" if needed else "✅"
            logger.info(f"   {status_emoji} {self.index_files[index_name]['description']}: {'BUILD' if needed else 'SKIP'}")
        
        results = {
            "initial_status": initial_status,
            "initialization_results": {},
            "total_time_seconds": 0,
            "overall_status": "in_progress"
        }
        
        try:
            # 1. Always initialize FAISS (core requirement)
            logger.info("\n📊 Phase 1: Core Vector Index")
            faiss_result = await self.initialize_faiss_index(needs_init.get("faiss_vector", False))
            results["initialization_results"]["faiss_vector"] = faiss_result
            
            if faiss_result["status"] == "failed":
                raise Exception(f"Critical FAISS initialization failed: {faiss_result.get('error')}")
            
            # 2. Initialize hybrid search indices
            logger.info("\n🔀 Phase 2: Hybrid Search Indices")
            hybrid_result = await self.initialize_hybrid_indices(needs_init.get("bm25_hybrid", False))
            results["initialization_results"]["bm25_hybrid"] = hybrid_result
            
            # 3. Initialize skill taxonomy
            logger.info("\n🎯 Phase 3: Skill Taxonomy")
            taxonomy_result = await self.initialize_skill_taxonomy(needs_init.get("skill_taxonomy", False))
            results["initialization_results"]["skill_taxonomy"] = taxonomy_result
            
            # 4. Initialize cross encoder
            logger.info("\n🔄 Phase 4: Cross Encoder")
            encoder_result = await self.initialize_cross_encoder()
            results["initialization_results"]["cross_encoder"] = encoder_result
            
            # Mark production service as initialized if available
            if self.production_search_service:
                self.production_search_service.is_initialized = True
            
            total_time = time.time() - total_start
            results["total_time_seconds"] = total_time
            results["overall_status"] = "success"
            
            # Final status check
            final_status = self.check_index_status()
            results["final_status"] = final_status
            
            # Summary
            logger.info(f"\n✅ INITIALIZATION COMPLETE")
            logger.info(f"📊 Total time: {total_time:.1f} seconds ({total_time/60:.1f} minutes)")
            logger.info(f"📁 All indices ready for application startup")
            
            return results
            
        except Exception as e:
            total_time = time.time() - total_start
            results["total_time_seconds"] = total_time
            results["overall_status"] = "failed"
            results["error"] = str(e)
            
            logger.error(f"❌ INITIALIZATION FAILED after {total_time:.1f}s: {e}")
            raise
    
    async def quick_status_check(self) -> Dict[str, Any]:
        """Quick check if application is ready to start"""
        status = self.check_index_status()
        
        # Check if critical indices exist
        critical_ready = all(
            config["all_exist"] 
            for config in status.values() 
            if config["critical"]
        )
        
        return {
            "ready_for_startup": critical_ready,
            "index_status": status,
            "recommendation": "start_immediately" if critical_ready else "run_initialization_first"
        }


async def auto_initialize_on_startup(embedding_service, vector_store, production_search_service=None) -> Dict[str, Any]:
    """
    Auto-initialization function to be called from app.py startup.
    
    This replaces the individual initialization calls and handles everything in one place.
    """
    initializer = StartupInitializer(embedding_service, vector_store, production_search_service)
    
    # Quick check first
    quick_check = await initializer.quick_status_check()
    
    if quick_check["ready_for_startup"]:
        logger.info("✅ All critical indices found - starting application immediately")
        
        # Still need to load existing indices into memory
        await vector_store.load_jobs_from_db(force_reload=False)
        
        # Initialize production service with existing indices
        if production_search_service:
            try:
                await production_search_service.initialize(force_retrain=False)
            except Exception as e:
                logger.warning(f"Production service initialization failed: {e}")
        
        return {
            "status": "quick_start",
            "message": "Application started with existing indices",
            "index_status": quick_check["index_status"]
        }
    else:
        logger.info("🔄 Missing indices detected - running full initialization")
        return await initializer.full_initialization(force_rebuild=False)