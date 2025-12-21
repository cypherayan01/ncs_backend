import re
import pickle
import logging
import asyncio
import threading
from typing import Dict, List, Set, Tuple, Optional, Any
from collections import defaultdict, Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import asyncpg

from config.database import DB_CONFIG
from services.cache_manager import cached_skill_expansion

logger = logging.getLogger(__name__)


@dataclass
class SkillNode:
    """Represents a skill in the taxonomy"""
    name: str
    category: str
    aliases: Set[str]
    related_skills: Set[str]
    frequency: int
    confidence_score: float
    sector_associations: Dict[str, float]


@dataclass
class SectorPrediction:
    """Sector prediction result"""
    sector_name: str
    confidence: float
    supporting_skills: List[str]
    prediction_method: str


class SkillTaxonomyService:
    """Production-level skill taxonomy service with ML training on current dataset"""
    
    def __init__(self):
        self.skill_graph = nx.Graph()
        self.skill_nodes: Dict[str, SkillNode] = {}
        self.sector_classifier = None
        self.vectorizer = None
        self.label_encoder = None
        self.is_trained = False
        self._lock = threading.Lock()
        
        # Files for persistence
        self.taxonomy_file = "skill_taxonomy.pkl"
        self.classifier_file = "sector_classifier.pkl"
        self.vectorizer_file = "skill_vectorizer.pkl"
        
        # Training data
        self.training_data = []
        self.sector_skill_mapping = defaultdict(set)

    async def initialize_and_train(self, force_retrain: bool = False):
        """Initialize skill taxonomy and train models on current dataset"""
        with self._lock:
            try:
                # Try loading existing models
                if not force_retrain and self._load_existing_models():
                    logger.info("Loaded existing skill taxonomy and models")
                    self.is_trained = True
                    return
                
                logger.info("Building skill taxonomy and training models from dataset...")
                
                # Step 1: Extract and analyze skills from database
                await self._extract_skills_from_dataset()
                
                # Step 2: Build skill taxonomy
                self._build_skill_taxonomy()
                
                # Step 3: Train sector classification model
                await self._train_sector_classifier()
                
                # Step 4: Save models
                self._save_models()
                
                self.is_trained = True
                logger.info("Successfully trained skill taxonomy and sector classifier")
                
            except Exception as e:
                logger.error(f"Failed to initialize skill taxonomy: {e}")
                raise

    def _load_existing_models(self) -> bool:
        """Load existing trained models"""
        try:
            import os
            if not all(os.path.exists(f) for f in [
                self.taxonomy_file, self.classifier_file, self.vectorizer_file
            ]):
                return False
            
            # Load skill taxonomy
            with open(self.taxonomy_file, 'rb') as f:
                taxonomy_data = pickle.load(f)
                self.skill_nodes = taxonomy_data['skill_nodes']
                self.skill_graph = taxonomy_data['skill_graph']
                self.sector_skill_mapping = taxonomy_data['sector_skill_mapping']
            
            # Load classifier
            with open(self.classifier_file, 'rb') as f:
                self.sector_classifier = pickle.load(f)
            
            # Load vectorizer
            with open(self.vectorizer_file, 'rb') as f:
                self.vectorizer = pickle.load(f)
                self.label_encoder = pickle.load(f)
            
            logger.info(f"Loaded taxonomy with {len(self.skill_nodes)} skills")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load existing models: {e}")
            return False

    async def _extract_skills_from_dataset(self):
        """Extract and analyze skills from the job database"""
        conn = await asyncpg.connect(**DB_CONFIG)
        try:
            # Fetch jobs with skills - use functionalareaname as sector
            rows = await conn.fetch("""
                SELECT 
                    functionalareaname as sector, functionalrolename,
                    keywords, title, description
                FROM vacancies_summary 
                WHERE (keywords IS NOT NULL AND keywords != '')
                   OR (title IS NOT NULL AND title != '')
                   OR (description IS NOT NULL AND description != '')
                ORDER BY ncspjobid;
            """)
            
            logger.info(f"Analyzing {len(rows)} job records for skill extraction")
            
            skill_frequency = Counter()
            skill_sector_mapping = defaultdict(lambda: defaultdict(int))
            all_skills_set = set()
            
            for row in rows:
                sector = row['sector']  # This is functionalareaname from the query
                keywords = row['keywords'] or ''
                title = row['title'] or ''
                description = row['description'] or ''
                
                # Extract skills from keywords (primary source)
                if keywords:
                    skills = self._extract_skills_from_text(keywords)
                    for skill in skills:
                        skill_frequency[skill] += 1
                        skill_sector_mapping[skill][sector] += 1
                        all_skills_set.add(skill)
                        self.sector_skill_mapping[sector].add(skill)
                
                # Also extract from title and description for context
                combined_text = f"{title} {description}"
                additional_skills = self._extract_skills_from_text(combined_text)
                for skill in additional_skills:
                    if skill not in skills:  # Avoid double counting
                        skill_frequency[skill] += 0.5  # Lower weight
                        skill_sector_mapping[skill][sector] += 0.5
                
                # Store for training data (only if sector is available)
                if sector:
                    self.training_data.append({
                        'sector': sector,  # This is functionalareaname
                        'functional_area': sector,  # Same as sector
                        'role': row['functionalrolename'],
                        'skills': list(skills),
                        'text': combined_text
                    })
            
            # Create skill nodes
            self.skill_nodes = {}
            for skill, frequency in skill_frequency.items():
                if frequency >= 2:  # Minimum frequency threshold
                    # Calculate sector associations
                    sector_associations = {}
                    total_occurrences = sum(skill_sector_mapping[skill].values())
                    
                    for sector, count in skill_sector_mapping[skill].items():
                        sector_associations[sector] = count / total_occurrences
                    
                    # Determine primary category
                    primary_sector = max(sector_associations.items(), key=lambda x: x[1])[0]
                    category = self._map_sector_to_category(primary_sector)
                    
                    self.skill_nodes[skill] = SkillNode(
                        name=skill,
                        category=category,
                        aliases=self._generate_aliases(skill),
                        related_skills=set(),  # Will be populated later
                        frequency=int(frequency),
                        confidence_score=min(frequency / 100.0, 1.0),
                        sector_associations=sector_associations
                    )
            
            logger.info(f"Extracted {len(self.skill_nodes)} unique skills from dataset")
            
        finally:
            await conn.close()

    def _extract_skills_from_text(self, text: str) -> Set[str]:
        """Extract skills from text using pattern matching and cleaning"""
        if not text:
            return set()
        
        # Clean and split text
        text = text.lower()
        text = re.sub(r'[^\w\s\+\#\-\.]', ' ', text)  # Keep programming symbols
        
        skills = set()
        
        # Split by common delimiters
        raw_skills = re.split(r'[,;\n\r\|\&]', text)
        
        for skill in raw_skills:
            skill = skill.strip()
            
            # Skip short or meaningless terms
            if len(skill) < 2 or skill in ['and', 'or', 'with', 'the', 'of', 'in', 'to']:
                continue
            
            # Clean skill name
            skill = self._clean_skill_name(skill)
            
            if self._is_valid_skill(skill):
                skills.add(skill)
        
        return skills

    def _clean_skill_name(self, skill: str) -> str:
        """Clean and normalize skill name"""
        # Remove common prefixes/suffixes
        skill = re.sub(r'^(experience in|knowledge of|expertise in|skilled in)\s+', '', skill)
        skill = re.sub(r'\s+(experience|knowledge|skills?)$', '', skill)
        
        # Normalize whitespace
        skill = ' '.join(skill.split())
        
        # Handle common programming language variations
        skill_mappings = {
            'javascript': 'JavaScript',
            'js': 'JavaScript',
            'typescript': 'TypeScript',
            'ts': 'TypeScript',
            'python': 'Python',
            'java': 'Java',
            'c++': 'C++',
            'c#': 'C#',
            'reactjs': 'React',
            'react.js': 'React',
            'nodejs': 'Node.js',
            'node.js': 'Node.js',
            'mysql': 'MySQL',
            'postgresql': 'PostgreSQL',
            'mongodb': 'MongoDB'
        }
        
        return skill_mappings.get(skill.lower(), skill.title())

    def _is_valid_skill(self, skill: str) -> bool:
        """Validate if extracted text is actually a skill"""
        if len(skill) < 2 or len(skill) > 50:
            return False
        
        # Skip common words that aren't skills
        non_skills = {
            'good', 'excellent', 'strong', 'basic', 'advanced', 'required',
            'must', 'should', 'will', 'can', 'ability', 'skills', 'experience',
            'years', 'minimum', 'maximum', 'plus', 'bonus', 'preferred'
        }
        
        if skill.lower() in non_skills:
            return False
        
        # Must contain at least one letter
        if not re.search(r'[a-zA-Z]', skill):
            return False
        
        return True

    def _map_sector_to_category(self, functional_area: str) -> str:
        """Map functional area to skill category"""
        if not functional_area:
            return 'general'
            
        area_lower = functional_area.lower()
        
        # Map based on functional area names
        if 'technology' in area_lower or 'software' in area_lower or 'it' in area_lower or 'computer' in area_lower:
            return 'technology'
        elif 'finance' in area_lower or 'banking' in area_lower or 'accounting' in area_lower:
            return 'finance'
        elif 'healthcare' in area_lower or 'medical' in area_lower or 'nursing' in area_lower or 'hospital' in area_lower:
            return 'healthcare'
        elif 'education' in area_lower or 'teaching' in area_lower or 'training' in area_lower:
            return 'education'
        elif 'manufacturing' in area_lower or 'production' in area_lower or 'engineering' in area_lower:
            return 'manufacturing'
        elif 'retail' in area_lower or 'sales' in area_lower or 'marketing' in area_lower:
            return 'retail'
        elif 'human' in area_lower and 'resource' in area_lower:
            return 'hr'
        elif 'administration' in area_lower or 'admin' in area_lower or 'office' in area_lower:
            return 'administration'
        elif 'customer' in area_lower or 'service' in area_lower:
            return 'service'
        else:
            return 'general'

    def _generate_aliases(self, skill: str) -> Set[str]:
        """Generate common aliases for a skill"""
        aliases = set()
        skill_lower = skill.lower()
        
        # Common abbreviations and variations
        alias_mapping = {
            'javascript': ['js', 'ecmascript'],
            'typescript': ['ts'],
            'python': ['py'],
            'machine learning': ['ml', 'ai', 'artificial intelligence'],
            'artificial intelligence': ['ai', 'ml', 'machine learning'],
            'user interface': ['ui'],
            'user experience': ['ux'],
            'application programming interface': ['api'],
            'structured query language': ['sql'],
            'cascading style sheets': ['css'],
            'hypertext markup language': ['html']
        }
        
        # Add predefined aliases
        if skill_lower in alias_mapping:
            aliases.update(alias_mapping[skill_lower])
        
        # Add common variations
        if ' ' in skill:
            # Add version without spaces
            aliases.add(skill.replace(' ', ''))
            # Add version with dots
            aliases.add(skill.replace(' ', '.'))
        
        return aliases

    def _build_skill_taxonomy(self):
        """Build skill relationship graph"""
        logger.info("Building skill relationship graph...")
        
        # Add all skills as nodes
        for skill_name, skill_node in self.skill_nodes.items():
            self.skill_graph.add_node(skill_name, **{
                'category': skill_node.category,
                'frequency': skill_node.frequency,
                'confidence': skill_node.confidence_score
            })
        
        # Build relationships based on co-occurrence in jobs
        skill_cooccurrence = defaultdict(lambda: defaultdict(int))
        
        for job_data in self.training_data:
            skills = job_data['skills']
            # Count co-occurrences
            for i, skill1 in enumerate(skills):
                for j, skill2 in enumerate(skills):
                    if i != j and skill1 in self.skill_nodes and skill2 in self.skill_nodes:
                        skill_cooccurrence[skill1][skill2] += 1
        
        # Add edges based on co-occurrence strength
        for skill1, related_skills in skill_cooccurrence.items():
            total_skill1_occurrences = self.skill_nodes[skill1].frequency
            
            for skill2, cooccurrence_count in related_skills.items():
                # Calculate relationship strength
                strength = cooccurrence_count / max(total_skill1_occurrences, 1)
                
                if strength >= 0.1:  # Minimum relationship threshold
                    self.skill_graph.add_edge(skill1, skill2, weight=strength)
                    
                    # Update related skills
                    self.skill_nodes[skill1].related_skills.add(skill2)
                    self.skill_nodes[skill2].related_skills.add(skill1)
        
        logger.info(f"Built skill graph with {self.skill_graph.number_of_nodes()} nodes and {self.skill_graph.number_of_edges()} edges")

    async def _train_sector_classifier(self):
        """Train ML model for sector classification"""
        logger.info("Training sector classification model...")
        
        if not self.training_data:
            logger.warning("No training data available for sector classification")
            return
        
        # Prepare training data
        X_texts = []
        y_sectors = []
        
        for job_data in self.training_data:
            # Combine skills and text for features
            skills_text = ' '.join(job_data['skills'])
            combined_text = f"{skills_text} {job_data['text'][:200]}"  # Limit text length
            
            X_texts.append(combined_text)
            y_sectors.append(job_data['sector'])
        
        # Check sector distribution
        sector_counts = Counter(y_sectors)
        logger.info(f"Sector distribution: {dict(sector_counts)}")
        
        # Filter out sectors with insufficient data (less than 2 samples)
        sufficient_sectors = {sector for sector, count in sector_counts.items() if count >= 2}
        
        if len(sufficient_sectors) < 2:
            logger.warning("Insufficient sector diversity for training. Skipping sector classification.")
            return
        
        # Filter training data to only include sectors with sufficient samples
        filtered_X_texts = []
        filtered_y_sectors = []
        
        for i, sector in enumerate(y_sectors):
            if sector in sufficient_sectors:
                filtered_X_texts.append(X_texts[i])
                filtered_y_sectors.append(sector)
        
        logger.info(f"Training with {len(filtered_X_texts)} samples from {len(sufficient_sectors)} sectors")
        
        # Create TF-IDF features
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2
        )
        
        X_features = self.vectorizer.fit_transform(filtered_X_texts)
        
        # Encode labels
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(filtered_y_sectors)
        
        # Check if we have enough data for train/test split
        if len(set(y_encoded)) < 2 or len(y_encoded) < 4:
            logger.warning("Insufficient data for train/test split. Training on full dataset.")
            X_train, X_test = X_features, X_features
            y_train, y_test = y_encoded, y_encoded
        else:
            # Split data for training
            try:
                X_train, X_test, y_train, y_test = train_test_split(
                    X_features, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
                )
            except ValueError:
                # If stratification fails, split without stratification
                X_train, X_test, y_train, y_test = train_test_split(
                    X_features, y_encoded, test_size=0.2, random_state=42
                )
        
        # Train Random Forest classifier
        self.sector_classifier = RandomForestClassifier(
            n_estimators=min(100, len(filtered_X_texts) * 2),  # Adjust based on data size
            max_depth=min(20, len(sufficient_sectors) * 3),
            random_state=42,
            class_weight='balanced'
        )
        
        self.sector_classifier.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = self.sector_classifier.predict(X_test)
        accuracy = (y_pred == y_test).mean()
        
        logger.info(f"Sector classifier trained with accuracy: {accuracy:.3f}")
        logger.info(f"Model trained on {len(filtered_y_sectors)} samples across {len(sufficient_sectors)} sectors")

    def _save_models(self):
        """Save trained models to disk"""
        try:
            # Save skill taxonomy
            taxonomy_data = {
                'skill_nodes': self.skill_nodes,
                'skill_graph': self.skill_graph,
                'sector_skill_mapping': dict(self.sector_skill_mapping)
            }
            with open(self.taxonomy_file, 'wb') as f:
                pickle.dump(taxonomy_data, f)
            
            # Save classifier
            with open(self.classifier_file, 'wb') as f:
                pickle.dump(self.sector_classifier, f)
            
            # Save vectorizer and label encoder
            with open(self.vectorizer_file, 'wb') as f:
                pickle.dump(self.vectorizer, f)
                pickle.dump(self.label_encoder, f)
            
            logger.info("Successfully saved all trained models")
            
        except Exception as e:
            logger.error(f"Failed to save models: {e}")

    @cached_skill_expansion(ttl=43200)
    async def expand_skills(self, input_skills: List[str]) -> Dict[str, Any]:
        """Expand skills with related skills and categories"""
        if not self.is_trained:
            raise ValueError("Skill taxonomy not trained yet")
        
        expanded_skills = set(input_skills)
        skill_categories = defaultdict(list)
        related_skills = set()
        
        for skill in input_skills:
            # Find exact matches and similar skills
            matched_skills = self._find_matching_skills(skill)
            
            for matched_skill in matched_skills:
                if matched_skill in self.skill_nodes:
                    skill_node = self.skill_nodes[matched_skill]
                    
                    # Add to category
                    skill_categories[skill_node.category].append(matched_skill)
                    
                    # Add related skills (top 3 most related)
                    if matched_skill in self.skill_graph:
                        neighbors = list(self.skill_graph.neighbors(matched_skill))
                        neighbors.sort(key=lambda x: self.skill_graph[matched_skill][x]['weight'], reverse=True)
                        
                        for neighbor in neighbors[:3]:
                            related_skills.add(neighbor)
        
        # Add high-confidence related skills
        for related_skill in list(related_skills)[:5]:  # Limit to top 5
            expanded_skills.add(related_skill)
        
        return {
            'expanded_skills': list(expanded_skills),
            'skill_categories': dict(skill_categories),
            'related_skills': list(related_skills),
            'expansion_confidence': self._calculate_expansion_confidence(input_skills, expanded_skills)
        }

    def _find_matching_skills(self, input_skill: str) -> List[str]:
        """Find skills that match the input (exact, aliases, similar)"""
        input_lower = input_skill.lower()
        matches = []
        
        # Exact match
        for skill_name in self.skill_nodes:
            if skill_name.lower() == input_lower:
                matches.append(skill_name)
        
        # Alias match
        for skill_name, skill_node in self.skill_nodes.items():
            if input_lower in [alias.lower() for alias in skill_node.aliases]:
                matches.append(skill_name)
        
        # Partial match
        if not matches:
            for skill_name in self.skill_nodes:
                if input_lower in skill_name.lower() or skill_name.lower() in input_lower:
                    matches.append(skill_name)
        
        return matches

    def predict_sector(self, skills: List[str], job_text: str = "") -> SectorPrediction:
        """Predict most likely sector based on skills"""
        if not self.is_trained or not self.sector_classifier:
            raise ValueError("Sector classifier not trained yet")
        
        # Prepare input
        skills_text = ' '.join(skills)
        combined_text = f"{skills_text} {job_text[:200]}"
        
        # Vectorize
        X_features = self.vectorizer.transform([combined_text])
        
        # Predict
        probabilities = self.sector_classifier.predict_proba(X_features)[0]
        predicted_class = np.argmax(probabilities)
        confidence = probabilities[predicted_class]
        
        # Get sector name
        sector_name = self.label_encoder.inverse_transform([predicted_class])[0]
        
        # Find supporting skills
        supporting_skills = []
        for skill in skills:
            if skill.lower() in self.sector_skill_mapping.get(sector_name, set()):
                supporting_skills.append(skill)
        
        return SectorPrediction(
            sector_name=sector_name,
            confidence=float(confidence),
            supporting_skills=supporting_skills,
            prediction_method="ml_classifier"
        )

    def _calculate_expansion_confidence(self, original_skills: List[str], expanded_skills: Set[str]) -> float:
        """Calculate confidence score for skill expansion"""
        if not original_skills:
            return 0.0
        
        # Base confidence from known skills
        known_skills = sum(1 for skill in original_skills if self._find_matching_skills(skill))
        base_confidence = known_skills / len(original_skills)
        
        # Penalty for excessive expansion
        expansion_ratio = len(expanded_skills) / len(original_skills)
        expansion_penalty = max(0, (expansion_ratio - 2) * 0.1)  # Penalty if more than 2x expansion
        
        return max(0.0, min(1.0, base_confidence - expansion_penalty))

    def get_skill_statistics(self) -> Dict[str, Any]:
        """Get statistics about the skill taxonomy"""
        if not self.is_trained:
            return {"error": "Taxonomy not trained"}
        
        categories = defaultdict(int)
        for skill_node in self.skill_nodes.values():
            categories[skill_node.category] += 1
        
        return {
            'total_skills': len(self.skill_nodes),
            'categories': dict(categories),
            'graph_nodes': self.skill_graph.number_of_nodes(),
            'graph_edges': self.skill_graph.number_of_edges(),
            'training_samples': len(self.training_data),
            'sectors': len(self.label_encoder.classes_) if self.label_encoder else 0
        }