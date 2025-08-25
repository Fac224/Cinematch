import numpy as np
from typing import Dict, List, Optional, Any
try:
    import face_recognition
    FACE_RECOGNITION_AVAILABLE = True
except:
    FACE_RECOGNITION_AVAILABLE = False
from known_actors.sample_actors import get_actor_encodings, get_actor_info

def calculate_cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Calculate cosine similarity between two vectors."""
    try:
        min_len = min(len(vec1), len(vec2))
        vec1 = vec1[:min_len]
        vec2 = vec2[:min_len]
        
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        similarity = dot_product / (norm1 * norm2)
        return (similarity + 1) / 2  # Normalize to 0-1 range
    except:
        return 0.0

class ActorDatabase:
    """
    Manages the database of known actors and their facial encodings.
    """
    
    def __init__(self):
        """Initialize the actor database with known actors."""
        self.known_actors = {}
        self.actor_info = {}
        self._load_actors()
    
    def _load_actors(self):
        """Load actor encodings and information."""
        try:
            # Load pre-computed encodings
            self.known_actors = get_actor_encodings()
            self.actor_info = get_actor_info()
            
            print(f"Loaded {len(self.known_actors)} actors into database")
            
        except Exception as e:
            print(f"Error loading actor database: {e}")
            # Fallback to empty database
            self.known_actors = {}
            self.actor_info = {}
    
    def find_matches(self, face_encoding: np.ndarray, tolerance: float = 0.6) -> List[Dict[str, Any]]:
        """
        Find matching actors for a given face encoding.
        
        Args:
            face_encoding: The face encoding to match against
            tolerance: The tolerance for face matching (lower = more strict)
        
        Returns:
            List of dictionaries containing actor name and confidence score
        """
        matches = []
        
        if not self.known_actors:
            return matches
        
        for actor_name, known_encoding in self.known_actors.items():
            try:
                # Calculate face distance (lower = better match)
                if FACE_RECOGNITION_AVAILABLE:
                    try:
                        distance = face_recognition.face_distance([known_encoding], face_encoding)[0]
                    except:
                        distance = 1.0 - calculate_cosine_similarity(known_encoding, face_encoding)
                else:
                    distance = 1.0 - calculate_cosine_similarity(known_encoding, face_encoding)
                
                # Convert distance to confidence score (0-1, higher = more confident)
                confidence = max(0, 1 - distance)
                
                # Check if the match is within tolerance
                if distance <= tolerance:
                    matches.append({
                        'name': actor_name,
                        'confidence': confidence,
                        'distance': distance
                    })
                    
            except Exception as e:
                print(f"Error comparing with {actor_name}: {e}")
                continue
        
        # Sort by confidence (highest first)
        matches.sort(key=lambda x: x['confidence'], reverse=True)
        
        return matches
    
    def get_actor_info(self, actor_name: str) -> Optional[Dict[str, str]]:
        """
        Get additional information about an actor.
        
        Args:
            actor_name: Name of the actor
        
        Returns:
            Dictionary with actor information or None if not found
        """
        return self.actor_info.get(actor_name)
    
    def add_actor(self, name: str, face_encoding: np.ndarray, info: Optional[Dict[str, str]] = None):
        """
        Add a new actor to the database.
        
        Args:
            name: Actor's name
            face_encoding: Facial encoding for the actor
            info: Optional additional information about the actor
        """
        self.known_actors[name] = face_encoding
        if info:
            self.actor_info[name] = info
    
    def remove_actor(self, name: str):
        """
        Remove an actor from the database.
        
        Args:
            name: Actor's name to remove
        """
        if name in self.known_actors:
            del self.known_actors[name]
        if name in self.actor_info:
            del self.actor_info[name]
    
    def list_actors(self) -> List[str]:
        """
        Get a list of all actor names in the database.
        
        Returns:
            List of actor names
        """
        return list(self.known_actors.keys())
    
    def get_database_stats(self) -> Dict[str, int]:
        """
        Get statistics about the database.
        
        Returns:
            Dictionary with database statistics
        """
        return {
            'total_actors': len(self.known_actors),
            'actors_with_info': len(self.actor_info)
        }
