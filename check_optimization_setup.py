#!/usr/bin/env python3
"""
Optimization Setup Checker
==========================

Quick script to check your optimization setup and provide recommendations.
"""

import os
import asyncio
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


def check_files():
    """Check existing files"""
    files_status = {}
    
    files_to_check = [
        ("faiss_job_index.bin", "FAISS vector index"),
        ("job_metadata.pkl", "Job metadata"),
        ("azure_embeddings_cache.pkl", "Old cache (can reuse)"),
        ("optimized_embeddings_cache.pkl", "New optimized cache"),
        (".env", "Environment configuration"),
        ("services/optimized_embedding_pipeline.py", "Optimization engine")
    ]
    
    for filename, description in files_to_check:
        path = Path(filename)
        if path.exists():
            size_mb = path.stat().st_size / 1024 / 1024
            files_status[filename] = {
                "exists": True,
                "size_mb": size_mb,
                "description": description
            }
        else:
            files_status[filename] = {
                "exists": False,
                "description": description
            }
    
    return files_status


def check_environment():
    """Check environment variables"""
    required_vars = {
        "AZURE_OPENAI_API_KEY": "Azure OpenAI API key",
        "AZURE_OPENAI_ENDPOINT": "Azure OpenAI endpoint",
        "AZURE_EMBEDDING_DEPLOYMENT": "Embedding model deployment"
    }
    
    optimization_vars = {
        "EMBED_BATCH_SIZE": "Batch size for embeddings (default: 64)",
        "EMBED_CONCURRENCY": "Concurrent requests (default: 5)",
        "MAX_RETRIES": "Max retries (default: 3)",
        "BACKOFF_CAP_SECONDS": "Max backoff time (default: 30)"
    }
    
    env_status = {
        "required": {},
        "optimization": {}
    }
    
    # Check required vars
    for var, desc in required_vars.items():
        value = os.getenv(var)
        env_status["required"][var] = {
            "set": bool(value),
            "value": value if value else None,
            "description": desc
        }
    
    # Check optimization vars
    for var, desc in optimization_vars.items():
        value = os.getenv(var)
        env_status["optimization"][var] = {
            "set": bool(value),
            "value": value if value else None,
            "description": desc
        }
    
    return env_status


async def check_database_connection():
    """Test database connection and record count"""
    try:
        import asyncpg
        from config.database import DB_CONFIG
        
        conn = await asyncpg.connect(**DB_CONFIG)
        try:
            # Count records
            count = await conn.fetchval("""
                SELECT COUNT(*) 
                FROM vacancies_summary
                WHERE (keywords IS NOT NULL AND keywords != '')
                   OR (description IS NOT NULL AND description != '')
            """)
            
            # Sample record
            sample = await conn.fetchrow("""
                SELECT ncspjobid, title, keywords, description
                FROM vacancies_summary
                WHERE (keywords IS NOT NULL AND keywords != '')
                   OR (description IS NOT NULL AND description != '')
                LIMIT 1
            """)
            
            return {
                "success": True,
                "record_count": count,
                "sample_record": dict(sample) if sample else None
            }
            
        finally:
            await conn.close()
            
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


def print_status_report(files_status, env_status, db_status):
    """Print comprehensive status report"""
    
    print("🔍 OPTIMIZATION SETUP STATUS")
    print("=" * 50)
    
    # Files status
    print("\n📁 FILES STATUS:")
    print("-" * 30)
    for filename, info in files_status.items():
        if info["exists"]:
            size_str = f" ({info['size_mb']:.1f} MB)" if info.get('size_mb', 0) > 0.1 else ""
            print(f"✅ {filename}{size_str}")
            print(f"   {info['description']}")
        else:
            print(f"❌ {filename} - MISSING")
            print(f"   {info['description']}")
    
    # Environment status
    print("\n🔧 ENVIRONMENT CONFIGURATION:")
    print("-" * 30)
    
    print("Required Variables:")
    all_required_set = True
    for var, info in env_status["required"].items():
        if info["set"]:
            masked_value = info["value"][:10] + "..." if len(info["value"]) > 10 else info["value"]
            print(f"✅ {var}: {masked_value}")
        else:
            print(f"❌ {var}: NOT SET")
            all_required_set = False
    
    print("\nOptimization Variables:")
    for var, info in env_status["optimization"].items():
        if info["set"]:
            print(f"✅ {var}: {info['value']}")
        else:
            print(f"⚙️  {var}: Using default")
        print(f"   {info['description']}")
    
    # Database status
    print("\n🗄️  DATABASE STATUS:")
    print("-" * 30)
    if db_status["success"]:
        print(f"✅ Database connection: OK")
        print(f"📊 Total records: {db_status['record_count']:,}")
        if db_status["sample_record"]:
            sample = db_status["sample_record"]
            print(f"📋 Sample record: {sample['ncspjobid']} - {sample['title'][:50]}...")
    else:
        print(f"❌ Database connection failed: {db_status['error']}")
    
    # Recommendations
    print("\n💡 RECOMMENDATIONS:")
    print("-" * 30)
    
    if not all_required_set:
        print("🔴 CRITICAL: Set missing Azure OpenAI environment variables")
        print("   cp .env.optimized.example .env")
        print("   # Then edit .env with your credentials")
    
    if not files_status["faiss_job_index.bin"]["exists"]:
        if db_status["success"] and db_status["record_count"] > 0:
            estimated_time = db_status["record_count"] / 75 / 60  # ~75 records/second
            print(f"🔵 REBUILD NEEDED: Run index rebuild (~{estimated_time:.1f} min)")
            print("   python rebuild_index_script.py --force")
        else:
            print("🔴 Cannot rebuild: Fix database connection first")
    
    if not files_status["services/optimized_embedding_pipeline.py"]["exists"]:
        print("🔴 MISSING: Optimization files not found")
        print("   Make sure all optimization files are in place")
    
    # Performance prediction
    if db_status["success"] and all_required_set:
        record_count = db_status["record_count"]
        
        if files_status["faiss_job_index.bin"]["exists"]:
            print(f"🚀 READY: App will start instantly with {record_count:,} pre-indexed jobs")
        else:
            estimated_time = record_count / 75 / 60
            print(f"⏱️  ESTIMATE: {estimated_time:.1f} min to rebuild {record_count:,} records")
            print(f"   After rebuild: App starts instantly!")


async def main():
    """Main checker function"""
    print("Checking optimization setup...")
    
    # Check all components
    files_status = check_files()
    env_status = check_environment()
    db_status = await check_database_connection()
    
    # Print comprehensive report
    print_status_report(files_status, env_status, db_status)
    
    print(f"\n🎯 NEXT STEPS:")
    
    if not files_status["faiss_job_index.bin"]["exists"] and db_status["success"]:
        print("1. python rebuild_index_script.py --force")
        print("2. uvicorn app:app --host 0.0.0.0 --port 8000")
    elif files_status["faiss_job_index.bin"]["exists"]:
        print("✅ Ready to go: uvicorn app:app --host 0.0.0.0 --port 8000")
    else:
        print("❌ Fix configuration issues above first")


if __name__ == "__main__":
    asyncio.run(main())