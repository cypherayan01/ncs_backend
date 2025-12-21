import logging
from typing import List, Dict, Any
from config.database import DatabasePool

logger = logging.getLogger(__name__)

class DatabaseSuggestionService:
    """Service to get suggestions from database tables"""

    @staticmethod
    async def get_skill_suggestions(query: str, limit: int = 10) -> List[str]:
        """Get skill suggestions from sector_master table keywords based on user input"""
        try:
            async with DatabasePool.acquire() as conn:
                # Query to extract keywords from comma-separated keywords column
                search_query = """
                    WITH split_keywords AS (
                        SELECT DISTINCT TRIM(keyword) as keyword
                        FROM (
                            SELECT unnest(string_to_array(keywords, ',')) as keyword
                            FROM sector_master 
                            WHERE keywords IS NOT NULL 
                            AND keywords != ''
                        ) t
                        WHERE TRIM(keyword) != ''
                    )
                    SELECT keyword
                    FROM split_keywords
                    WHERE LOWER(keyword) LIKE LOWER($1)
                    OR LOWER(keyword) LIKE LOWER($2)
                    ORDER BY 
                        CASE 
                            WHEN LOWER(keyword) LIKE LOWER($1) THEN 1
                            ELSE 2
                        END,
                        keyword
                    LIMIT $3
                """
                
                # Search patterns: starts with query and contains query
                starts_with_pattern = f"{query}%"
                contains_pattern = f"%{query}%"
                
                rows = await conn.fetch(search_query, starts_with_pattern, contains_pattern, limit)
                
                suggestions = [row['keyword'] for row in rows if row['keyword']]
                
                logger.info(f"Found {len(suggestions)} keyword suggestions for query: '{query}'")
                return suggestions
                
        except Exception as e:
            logger.error(f"Failed to get skill suggestions from database: {e}")
            return []

    @staticmethod
    async def get_popular_skills(limit: int = 20) -> List[str]:
        """Get most popular/common keywords from sector_master table"""
        try:
            async with DatabasePool.acquire() as conn:
                # Get popular keywords from comma-separated keywords column
                query = """
                    WITH split_keywords AS (
                        SELECT DISTINCT TRIM(keyword) as keyword
                        FROM (
                            SELECT unnest(string_to_array(keywords, ',')) as keyword
                            FROM sector_master 
                            WHERE keywords IS NOT NULL 
                            AND keywords != ''
                        ) t
                        WHERE TRIM(keyword) != ''
                    )
                    SELECT keyword
                    FROM split_keywords
                    ORDER BY keyword
                    LIMIT $1
                """
                
                rows = await conn.fetch(query, limit)
                popular_skills = [row['keyword'] for row in rows]
                
                logger.info(f"Retrieved {len(popular_skills)} popular keywords")
                return popular_skills
                
        except Exception as e:
            logger.error(f"Failed to get popular skills from database: {e}")
            return []

    @staticmethod
    async def get_related_skills(base_skills: List[str], limit: int = 10) -> List[str]:
        """Get keywords related to the provided base skills"""
        try:
            if not base_skills:
                return []
                
            async with DatabasePool.acquire() as conn:
                # Find keywords that are different from base_skills
                placeholders = ', '.join([f'${i+2}' for i in range(len(base_skills))])
                
                query = f"""
                    WITH split_keywords AS (
                        SELECT DISTINCT TRIM(keyword) as keyword
                        FROM (
                            SELECT unnest(string_to_array(keywords, ',')) as keyword
                            FROM sector_master 
                            WHERE keywords IS NOT NULL 
                            AND keywords != ''
                        ) t
                        WHERE TRIM(keyword) != ''
                    )
                    SELECT keyword
                    FROM split_keywords
                    WHERE keyword NOT IN ({placeholders})
                    ORDER BY keyword
                    LIMIT $1
                """
                
                rows = await conn.fetch(query, limit, *base_skills)
                related_skills = [row['keyword'] for row in rows]
                
                logger.info(f"Found {len(related_skills)} related keywords for: {base_skills}")
                return related_skills
                
        except Exception as e:
            logger.error(f"Failed to get related skills from database: {e}")
            return []

    @staticmethod
    async def search_skills_advanced(query: str, excluded_skills: List[str] = None, limit: int = 10) -> Dict[str, Any]:
        """Advanced keyword search with filtering and context"""
        try:
            excluded_skills = excluded_skills or []
            logger.info(f"Starting search for query: '{query}', excluded: {excluded_skills}")
            
            async with DatabasePool.acquire() as conn:
                # First, let's test basic table access
                total_count = await conn.fetchval("SELECT COUNT(*) FROM sector_master")
                logger.info(f"Total rows in sector_master: {total_count}")
                
                keyword_count = await conn.fetchval("SELECT COUNT(*) FROM sector_master WHERE keywords IS NOT NULL AND keywords != ''")
                logger.info(f"Rows with non-empty keywords: {keyword_count}")
                
                if keyword_count == 0:
                    logger.warning("No rows with keywords found")
                    return {
                        'suggestions': [],
                        'query': query,
                        'total_found': 0,
                        'error': 'No keywords data available'
                    }
                
                # Try a simpler query first
                simple_test = await conn.fetch("SELECT keywords FROM sector_master WHERE keywords IS NOT NULL AND keywords != '' LIMIT 5")
                logger.info(f"Sample keywords: {[row['keywords'][:50] for row in simple_test]}")
                
                # Build exclusion clause
                exclusion_clause = ""
                params = [f"{query}%", f"%{query}%", limit]
                
                if excluded_skills:
                    exclusion_params = [f"LOWER(${i+4})" for i in range(len(excluded_skills))]
                    exclusion_clause = f"AND LOWER(keyword) NOT IN ({', '.join(exclusion_params)})"
                    params.extend(excluded_skills)
                
                search_query = f"""
                    WITH split_keywords AS (
                        SELECT DISTINCT TRIM(keyword) as keyword
                        FROM (
                            SELECT unnest(string_to_array(keywords, ',')) as keyword
                            FROM sector_master 
                            WHERE keywords IS NOT NULL 
                            AND keywords != ''
                        ) t
                        WHERE TRIM(keyword) != '' AND LENGTH(TRIM(keyword)) > 1
                    )
                    SELECT keyword,
                           CASE 
                               WHEN LOWER(keyword) LIKE LOWER($1) THEN 1
                               WHEN LOWER(keyword) LIKE LOWER($2) THEN 2
                               ELSE 3
                           END as relevance_score
                    FROM split_keywords
                    WHERE (LOWER(keyword) LIKE LOWER($1)
                           OR LOWER(keyword) LIKE LOWER($2))
                    {exclusion_clause}
                    ORDER BY relevance_score, keyword
                    LIMIT $3
                """
                
                logger.info(f"Executing query with params: {params}")
                rows = await conn.fetch(search_query, *params)
                logger.info(f"Query returned {len(rows)} rows")
                
                suggestions = []
                for row in rows:
                    suggestions.append({
                        'skill': row['keyword'],
                        'confidence': 1.0 - (row['relevance_score'] - 1) * 0.2,
                        'source': 'database',
                        'category': 'keyword'
                    })
                
                logger.info(f"Advanced keyword search found {len(suggestions)} suggestions for: '{query}'")
                
                return {
                    'suggestions': suggestions,
                    'query': query,
                    'total_found': len(suggestions),
                    'excluded_count': len(excluded_skills)
                }
                
        except Exception as e:
            logger.error(f"Advanced keyword search failed: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            return {
                'suggestions': [],
                'query': query,
                'total_found': 0,
                'error': str(e)
            }