import numpy as np
import pandas as pd
from typing import Optional, List, Dict, Tuple
from src.embeddings import Embedder

class RecommenderSystem:
    def __init__(self, data_path: str):
        self.df = pd.read_csv(data_path)
        self.embedder = Embedder()
        self._initialize_item_embeddings()
        self._initialize_genre_profiles()

    def _initialize_item_embeddings(self):
        # Rich text representation including Mood and Language
        texts = []
        for _, row in self.df.iterrows():
            text = f"Album: {row['album_name']} by {row['artist_name']}. Genre: {row['genre']}. Mood: {row['mood']}. Language: {row['language']}. Description: {row['description']}"
            texts.append(text)
        
        self.item_embeddings = np.array(self.embedder.encode(texts))
        
    def _initialize_genre_profiles(self):
        # Precompute mean embedding for each main genre for the Vibe Profile dashboard
        self.genre_embeddings = {}
        # simplify genres for the radar chart
        def map_genre(g):
            if "Rock" in g: return "Rock"
            if "Pop" in g: return "Pop"
            if "Hip Hop" in g: return "Hip Hop"
            if "Jazz" in g: return "Jazz"
            if "Electronic" in g or "Disco" in g: return "Electronic"
            if "Bollywood" in g: return "Bollywood"
            return "Other"
            
        self.df['base_genre'] = self.df['genre'].apply(map_genre)
        
        for g in self.df['base_genre'].unique():
            idx = self.df[self.df['base_genre'] == g].index
            mean_emb = np.mean(self.item_embeddings[idx], axis=0)
            # normalize
            norm = np.linalg.norm(mean_emb)
            if norm > 0:
                mean_emb = mean_emb / norm
            self.genre_embeddings[g] = mean_emb

    def get_initial_user_vector(self, user_text: str) -> np.ndarray:
        # Also store the raw text to do intent matching later
        self.last_user_text = user_text.lower()
        emb = self.embedder.encode([user_text])[0]
        return np.array(emb)
        
    def _parse_intent_boost(self, similarities: np.ndarray) -> np.ndarray:
        """Boosts similarities if the user's explicit keywords match an album's mood or language."""
        if not hasattr(self, 'last_user_text'):
            return similarities
            
        text = self.last_user_text
        boosts = np.zeros_like(similarities)
        
        for idx, row in self.df.iterrows():
            # If the user explicitly asks for a language (e.g. 'hindi')
            lang = str(row.get('language', '')).lower()
            if lang and lang in text:
                boosts[idx] += 0.2  # significant boost
                
            # If the user explicitly asks for a mood (e.g. 'party')
            mood = str(row.get('mood', '')).lower()
            if mood and mood in text:
                boosts[idx] += 0.15 # moderate boost
                
        return similarities + boosts

    def suggest_next(self, user_vector: np.ndarray, seen_ids: set, mode: str = "Safe Bet") -> Optional[Dict]:
        """
        Suggests the next album.
        mode: "Safe Bet" returns highest similarity.
              "Wildcard" introduces randomness to the similarities to encourage exploration.
        """
        if len(seen_ids) >= len(self.df):
            return None

        user_norm = np.linalg.norm(user_vector)
        if user_norm == 0: user_norm = 1.0
        
        item_norms = np.linalg.norm(self.item_embeddings, axis=1)
        item_norms[item_norms == 0] = 1.0
        
        similarities = np.dot(self.item_embeddings, user_vector) / (item_norms * user_norm)
        
        # Apply Keyword Intent Boost
        similarities = self._parse_intent_boost(similarities)
        
        # Apply Mode
        if mode == "Wildcard":
            # Add Gaussian noise to similarities to randomly boost lower-ranked items
            noise = np.random.normal(0, 0.3, size=similarities.shape)
            similarities = similarities + noise
        
        best_idx = -1
        best_sim = -float('inf')
        
        for idx in range(len(self.df)):
            item_id = self.df.iloc[idx]['id']
            if item_id not in seen_ids:
                if similarities[idx] > best_sim:
                    best_sim = similarities[idx]
                    best_idx = idx
                    
        if best_idx == -1:
            return None
            
        item_data = self.df.iloc[best_idx].to_dict()
        item_data['embedding'] = self.item_embeddings[best_idx]
        item_data['similarity'] = float(best_sim)
        
        # Extract intent to show in UI
        intent = []
        lang = str(item_data.get('language', '')).lower()
        if hasattr(self, 'last_user_text') and lang in self.last_user_text:
            intent.append(f"Language: {item_data['language']}")
            
        mood = str(item_data.get('mood', '')).lower()
        if hasattr(self, 'last_user_text') and mood in self.last_user_text:
            intent.append(f"Mood: {item_data['mood']}")
            
        item_data['matched_intent'] = intent
        
        return item_data

    def update_user_profile(self, user_vector: np.ndarray, item_vector: np.ndarray, feedback_type: str) -> np.ndarray:
        """
        Granular feedback updates.
        feedback_type determines the weight (beta).
        """
        alpha = 1.0
        beta = 0.0
        direction = 1
        
        if feedback_type == "Love it!":
            beta = 0.6
        elif feedback_type == "More of this Artist":
            beta = 0.8
        elif feedback_type == "Not my vibe":
            beta = 0.5
            direction = -1
        elif feedback_type == "Change the Genre":
            beta = 0.8
            direction = -1
            
        updated_vector = alpha * user_vector + (direction * beta * item_vector)
        norm = np.linalg.norm(updated_vector)
        if norm > 0:
            updated_vector = updated_vector / norm
            
        return updated_vector

    def get_vibe_analytics(self, user_vector: np.ndarray) -> Dict[str, float]:
        """Returns the similarity of the user's vector to different genres for the dashboard."""
        analytics = {}
        user_norm = np.linalg.norm(user_vector)
        if user_norm == 0: user_norm = 1.0
        
        for genre, g_emb in self.genre_embeddings.items():
            sim = np.dot(user_vector, g_emb) / user_norm
            # map similarity from [-1, 1] to roughly [0, 100]
            score = max(0, min(100, (sim + 0.5) * 66.6))
            analytics[genre] = float(score)
            
        return analytics
