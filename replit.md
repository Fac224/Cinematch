# Overview

Cinematch is an actor identification application that uses facial recognition technology to identify actors in uploaded images. The system combines computer vision capabilities with a curated database of known actors to provide real-time face detection and celebrity recognition. Built as a proof-of-concept prototype, it demonstrates the core functionality needed for celebrity identification apps while maintaining a simple, user-friendly interface through Streamlit.

# User Preferences

Preferred communication style: Simple, everyday language.

# System Architecture

## Frontend Architecture
The application uses Streamlit as the web framework, providing a simple and interactive user interface. The frontend features a movie-themed design with custom CSS styling, including gradient backgrounds and styled result cards. The interface is configured for wide layout with a collapsed sidebar and includes custom styling for confidence badges and actor result displays.

## Core Processing Pipeline
The system follows a modular architecture with three main processing components:

1. **Face Detection Module** (`face_detection.py`) - Handles image preprocessing, face location detection using HOG model, and face encoding generation. Includes image format conversion (BGR to RGB) and supports processing multiple faces with configurable limits.

2. **Actor Database Module** (`actor_database.py`) - Manages the known actors database and performs face matching operations. Uses distance-based comparison with configurable tolerance levels and returns confidence scores for matches.

3. **Utility Functions** (`utils.py`) - Provides helper functions for confidence score formatting with star ratings, IMDB URL generation, and actor name cleaning/standardization.

## Face Recognition Technology
The system leverages the `face_recognition` library built on top of Dlib and OpenCV. Key technical decisions include:

- HOG (Histogram of Oriented Gradients) model for face detection (faster but less accurate than CNN)
- 128-dimensional face encodings for comparison
- Distance-based matching with configurable tolerance (default 0.6)
- Support for multiple face detection with processing limits

## Data Management
The actor database uses an in-memory dictionary structure mapping actor names to their facial encodings. The current implementation includes:

- Sample actors module with demonstration encodings
- Fallback mechanisms for database loading errors
- Actor information storage for metadata
- Extensible design for real facial encoding integration

## Design Patterns
The application follows several key design patterns:

- **Modular separation** - Each major functionality is isolated in separate modules
- **Error handling** - Comprehensive try-catch blocks with fallback mechanisms
- **Configuration-driven** - Key parameters like confidence thresholds and face limits are configurable
- **Extensible architecture** - Database loading is abstracted to allow easy replacement with real actor encodings

# External Dependencies

## Core Libraries
- **Streamlit** - Web application framework for the user interface
- **face_recognition** - Primary facial recognition library (built on Dlib)
- **OpenCV (cv2)** - Computer vision operations and image processing
- **PIL (Pillow)** - Image manipulation and format handling
- **NumPy** - Numerical operations and array handling

## System Dependencies
- **Dlib** - Machine learning library (dependency of face_recognition)
- **face_recognition_models** - Pre-trained models for face detection and recognition

## External Integrations
- **IMDB** - URL generation for actor profile links (no direct API integration)
- The system is designed to be extensible for future integrations with:
  - Cloud-based face recognition APIs (AWS Rekognition, Azure Face)
  - External actor databases
  - Real-time video processing capabilities

## Development Tools
The project structure suggests it's designed for Python environments with support for:
- Image file processing (JPG, PNG formats)
- Web-based deployment through Streamlit
- Modular testing and development workflow