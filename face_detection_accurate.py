import cv2
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from PIL import Image
import os
import tempfile
from deepface import DeepFace

def detect_and_identify_faces(
    image: np.ndarray, 
    actor_database, 
    confidence_threshold: float = 0.6,
    max_faces: int = 5
) -> List[Dict[str, Any]]:
    """
    Detect faces in an image and identify known actors using DeepFace.
    
    Args:
        image: Input image as numpy array
        actor_database: ActorDatabase instance
        confidence_threshold: Minimum confidence for positive identification
        max_faces: Maximum number of faces to process
    
    Returns:
        List of dictionaries containing identification results
    """
    results = []
    
    try:
        # Ensure image is in RGB format
        if len(image.shape) == 3 and image.shape[2] == 3:
            rgb_image = image if image.shape[2] == 3 else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            rgb_image = image
        
        # Save image temporarily for DeepFace processing
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp_file:
            temp_image_path = temp_file.name
            # Convert to PIL and save
            pil_image = Image.fromarray(rgb_image.astype('uint8'))
            pil_image.save(temp_image_path)
        
        try:
            # Extract faces using DeepFace
            face_objs = DeepFace.extract_faces(
                img_path=temp_image_path,
                detector_backend='opencv',
                enforce_detection=False
            )
            
            if not face_objs:
                return results
            
            # Limit number of faces
            face_objs = face_objs[:max_faces]
            
            # Process each detected face
            for i, face_obj in enumerate(face_objs):
                # Convert face to proper format and save temporarily
                face_img = (face_obj * 255).astype('uint8')
                
                with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as face_temp:
                    face_temp_path = face_temp.name
                    face_pil = Image.fromarray(face_img)
                    face_pil.save(face_temp_path)
                
                # Get face embedding using DeepFace
                try:
                    embedding = DeepFace.represent(
                        img_path=face_temp_path,
                        model_name='Facenet',
                        enforce_detection=False
                    )[0]["embedding"]
                    
                    # Find best match in actor database
                    best_match = find_best_actor_match(np.array(embedding), actor_database, confidence_threshold)
                    
                    if best_match:
                        # Estimate face location (simplified)
                        h, w = rgb_image.shape[:2]
                        face_size = min(h, w) // 4
                        y_center = h // 2
                        x_center = w // 2
                        
                        face_location = (
                            max(0, y_center - face_size//2),  # top
                            min(w, x_center + face_size//2),  # right
                            min(h, y_center + face_size//2),  # bottom
                            max(0, x_center - face_size//2)   # left
                        )
                        
                        results.append({
                            'name': best_match['name'],
                            'confidence': best_match['confidence'],
                            'face_location': face_location,
                            'face_number': i + 1
                        })
                
                except Exception as face_error:
                    print(f"Error processing individual face: {face_error}")
                    continue
                finally:
                    # Clean up face temp file
                    try:
                        os.unlink(face_temp_path)
                    except:
                        pass
        
        finally:
            # Clean up main temp file
            try:
                os.unlink(temp_image_path)
            except:
                pass
    
    except Exception as e:
        print(f"Error in face detection: {e}")
        return []
    
    return results

def find_best_actor_match(face_embedding: np.ndarray, actor_database, confidence_threshold: float) -> Optional[Dict[str, Any]]:
    """
    Find the best matching actor for a face embedding.
    
    Args:
        face_embedding: Face embedding vector
        actor_database: ActorDatabase instance
        confidence_threshold: Minimum confidence required
    
    Returns:
        Best match dictionary or None
    """
    best_match = None
    best_similarity = 0.0
    
    # Get all known actors
    known_actors = actor_database.known_actors
    
    if not known_actors:
        return None
    
    # For each actor, calculate similarity
    for actor_name, actor_encoding in known_actors.items():
        try:
            # Calculate cosine similarity
            similarity = calculate_cosine_similarity(face_embedding, actor_encoding)
            
            # Convert to confidence (0-1 scale)
            confidence = max(0, similarity)
            
            if confidence >= confidence_threshold and confidence > best_similarity:
                best_similarity = confidence
                best_match = {
                    'name': actor_name,
                    'confidence': confidence
                }
        
        except Exception as e:
            print(f"Error comparing with {actor_name}: {e}")
            continue
    
    return best_match

def calculate_cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Calculate cosine similarity between two vectors.
    
    Args:
        vec1: First vector
        vec2: Second vector
    
    Returns:
        Cosine similarity score
    """
    try:
        # Ensure vectors are the same length
        min_len = min(len(vec1), len(vec2))
        vec1 = vec1[:min_len]
        vec2 = vec2[:min_len]
        
        # Calculate cosine similarity
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        similarity = dot_product / (norm1 * norm2)
        
        # Normalize to 0-1 range
        return (similarity + 1) / 2
    
    except Exception as e:
        print(f"Error calculating similarity: {e}")
        return 0.0

def preprocess_image_for_detection(image: np.ndarray) -> np.ndarray:
    """
    Preprocess image to improve face detection accuracy.
    
    Args:
        image: Input image
    
    Returns:
        Preprocessed image
    """
    try:
        # Convert to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image.shape[2] == 3 else image
        else:
            rgb_image = image
        
        # Enhance contrast and brightness for better detection
        lab = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to L channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        
        # Merge channels and convert back to RGB
        enhanced = cv2.merge([l, a, b])
        enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)
        
        return enhanced_rgb
        
    except Exception as e:
        print(f"Error in image preprocessing: {e}")
        return image

def extract_face_from_image(image: np.ndarray, face_location: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
    """
    Extract a face region from an image.
    
    Args:
        image: Source image
        face_location: Face bounding box (top, right, bottom, left)
    
    Returns:
        Cropped face image or None if extraction fails
    """
    try:
        top, right, bottom, left = face_location
        face_image = image[top:bottom, left:right]
        return face_image
    except Exception as e:
        print(f"Error extracting face: {e}")
        return None

def resize_image_for_processing(image: np.ndarray, max_width: int = 800) -> np.ndarray:
    """
    Resize image to optimize processing speed while maintaining quality.
    
    Args:
        image: Input image
        max_width: Maximum width for the resized image
    
    Returns:
        Resized image
    """
    try:
        height, width = image.shape[:2]
        
        if width > max_width:
            # Calculate new height maintaining aspect ratio
            ratio = max_width / width
            new_height = int(height * ratio)
            
            # Resize image
            resized = cv2.resize(image, (max_width, new_height), interpolation=cv2.INTER_AREA)
            return resized
        
        return image
        
    except Exception as e:
        print(f"Error resizing image: {e}")
        return image

def validate_image_quality(image: np.ndarray) -> Dict[str, Any]:
    """
    Analyze image quality for face detection suitability.
    
    Args:
        image: Input image
    
    Returns:
        Dictionary with quality metrics and recommendations
    """
    try:
        # Calculate image statistics
        height, width = image.shape[:2]
        
        # Convert to grayscale for analysis
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Calculate metrics
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        brightness = np.mean(np.array(gray))
        contrast = np.std(np.array(gray))
        
        # Determine quality
        quality_issues = []
        
        if blur_score < 100:
            quality_issues.append("Image appears blurry")
        
        if brightness < 50:
            quality_issues.append("Image is too dark")
        elif brightness > 200:
            quality_issues.append("Image is too bright")
        
        if contrast < 30:
            quality_issues.append("Low contrast")
        
        if width < 300 or height < 300:
            quality_issues.append("Image resolution is low")
        
        return {
            'blur_score': blur_score,
            'brightness': brightness,
            'contrast': contrast,
            'resolution': f"{width}x{height}",
            'quality_issues': quality_issues,
            'suitable_for_detection': len(quality_issues) == 0
        }
        
    except Exception as e:
        return {
            'error': str(e),
            'suitable_for_detection': False
        }