import re
from typing import Optional
import urllib.parse

def format_confidence_score(confidence: float) -> str:
    """
    Format confidence score for display.
    
    Args:
        confidence: Confidence score between 0 and 1
    
    Returns:
        Formatted confidence string
    """
    percentage = confidence * 100
    
    if percentage >= 90:
        return f"{percentage:.1f}% ⭐⭐⭐"
    elif percentage >= 75:
        return f"{percentage:.1f}% ⭐⭐"
    elif percentage >= 60:
        return f"{percentage:.1f}% ⭐"
    else:
        return f"{percentage:.1f}%"

def generate_imdb_url(actor_name: str) -> str:
    """
    Generate IMDB search URL for an actor.
    
    Args:
        actor_name: Name of the actor
    
    Returns:
        IMDB search URL
    """
    # Clean and format the actor name for URL
    clean_name = re.sub(r'[^\w\s-]', '', actor_name)
    encoded_name = urllib.parse.quote_plus(clean_name)
    
    return f"https://www.imdb.com/find?q={encoded_name}&s=nm&ref=fn_nm"

def clean_actor_name(name: str) -> str:
    """
    Clean and standardize actor name.
    
    Args:
        name: Raw actor name
    
    Returns:
        Cleaned actor name
    """
    # Remove extra whitespace and standardize capitalization
    cleaned = ' '.join(name.strip().split())
    
    # Capitalize each word
    return cleaned.title()

def format_file_size(size_bytes: int) -> str:
    """
    Format file size in human-readable format.
    
    Args:
        size_bytes: Size in bytes
    
    Returns:
        Formatted size string
    """
    if size_bytes == 0:
        return "0 B"
    
    size_names = ["B", "KB", "MB", "GB"]
    i = 0
    size_value = float(size_bytes)
    while size_value >= 1024 and i < len(size_names) - 1:
        size_value /= 1024.0
        i += 1
    
    return f"{size_value:.1f} {size_names[i]}"

def validate_image_file(filename: str) -> bool:
    """
    Validate if a file is a supported image format.
    
    Args:
        filename: Name of the file
    
    Returns:
        True if supported, False otherwise
    """
    supported_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff'}
    
    if not filename:
        return False
    
    extension = filename.lower().split('.')[-1]
    return f'.{extension}' in supported_extensions

def get_display_name(actor_name: str) -> str:
    """
    Get display-friendly version of actor name.
    
    Args:
        actor_name: Actor's name
    
    Returns:
        Display-friendly name
    """
    # Handle common name variations
    display_name = actor_name.replace('_', ' ')
    display_name = clean_actor_name(display_name)
    
    return display_name

def calculate_match_quality(confidence: float, face_size: Optional[tuple] = None) -> str:
    """
    Calculate overall match quality based on confidence and other factors.
    
    Args:
        confidence: Match confidence score
        face_size: Optional tuple of (width, height) of detected face
    
    Returns:
        Quality description
    """
    if confidence >= 0.9:
        return "Excellent Match"
    elif confidence >= 0.8:
        return "Very Good Match"
    elif confidence >= 0.7:
        return "Good Match"
    elif confidence >= 0.6:
        return "Fair Match"
    else:
        return "Uncertain Match"

def format_processing_time(seconds: float) -> str:
    """
    Format processing time for display.
    
    Args:
        seconds: Processing time in seconds
    
    Returns:
        Formatted time string
    """
    if seconds < 1:
        return f"{seconds*1000:.0f}ms"
    elif seconds < 60:
        return f"{seconds:.1f}s"
    else:
        minutes = int(seconds // 60)
        remaining_seconds = seconds % 60
        return f"{minutes}m {remaining_seconds:.1f}s"

def generate_social_share_text(actor_name: str, confidence: float) -> str:
    """
    Generate text for social media sharing.
    
    Args:
        actor_name: Identified actor name
        confidence: Confidence score
    
    Returns:
        Share-friendly text
    """
    confidence_pct = confidence * 100
    return f"🎬 Just identified {actor_name} with {confidence_pct:.1f}% confidence using Cinematch! #ActorDetection #Movies"
