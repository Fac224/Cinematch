import streamlit as st
import numpy as np
from PIL import Image
import io
from face_detection_accurate import detect_and_identify_faces
from actor_database import ActorDatabase
from utils import format_confidence_score, generate_imdb_url

# Configure page
st.set_page_config(
    page_title="🎬 Cinematch - Actor Detector",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for movie-themed styling
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        margin-bottom: 2rem;
        color: white;
    }
    
    .feature-box {
        background-color: rgba(255, 255, 255, 0.05);
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #ff6b6b;
        margin: 1rem 0;
    }
    
    .actor-result {
        background: linear-gradient(135deg, #ff9a9e 0%, #fecfef 100%);
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        color: #333;
        text-align: center;
    }
    
    .confidence-badge {
        background-color: #4CAF50;
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 15px;
        font-size: 0.8rem;
        margin: 0.5rem;
    }
    
    .imdb-button {
        background-color: #f5c842;
        color: #000;
        padding: 0.8rem 2rem;
        border-radius: 25px;
        text-decoration: none;
        font-weight: bold;
        display: inline-block;
        margin: 1rem;
        transition: all 0.3s ease;
    }
    
    .scanning-animation {
        text-align: center;
        padding: 2rem;
    }
    
    .theater-mode {
        background-color: #000;
        color: #fff;
    }
</style>
""", unsafe_allow_html=True)

# Initialize actor database
@st.cache_resource
def load_actor_database():
    return ActorDatabase()

def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🎬 Cinematch</h1>
        <h3>Instant Actor Recognition & IMDB Information</h3>
        <p>Upload a photo to identify actors and get instant IMDB details</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load database
    actor_db = load_actor_database()
    
    # Sidebar for settings
    with st.sidebar:
        st.header("⚙️ Settings")
        confidence_threshold = st.slider(
            "Confidence Threshold", 
            min_value=0.3, 
            max_value=0.8, 
            value=0.6,
            help="Higher values require more certain matches"
        )
        
        max_faces = st.selectbox(
            "Max Faces to Detect",
            options=[1, 3, 5, 10],
            index=1,
            help="Maximum number of faces to analyze in one image"
        )
        
        theater_mode = st.checkbox(
            "🎭 Theater Mode",
            help="Optimized for discrete use in dark environments"
        )
        
        st.markdown("---")
        st.markdown("### 📱 Mobile Tip")
        st.info("For best results in theaters, use your phone's camera flash or screen brightness for better face detection.")
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        <div class="feature-box">
            <h4>📸 Upload Your Image</h4>
            <p>Choose a clear photo with visible faces. The app works best with:</p>
            <ul>
                <li>Well-lit faces</li>
                <li>Front-facing or slightly angled shots</li>
                <li>High-resolution images</li>
                <li>Multiple actors in frame supported</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader(
            "Choose an image file",
            type=["jpg", "jpeg", "png", "bmp"],
            help="Supported formats: JPG, PNG, BMP"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Analysis button
            if st.button("🔍 Analyze Faces", type="primary", use_container_width=True):
                with st.spinner("🎬 Scanning for actors..."):
                    # Convert PIL image to numpy array for face_recognition
                    image_array = np.array(image)
                    
                    # Detect and identify faces
                    results = detect_and_identify_faces(
                        image_array, 
                        actor_db,
                        confidence_threshold=confidence_threshold,
                        max_faces=max_faces
                    )
                    
                    if results:
                        st.success(f"🎯 Found {len(results)} face(s)!")
                        
                        for i, result in enumerate(results):
                            actor_name = result['name']
                            confidence = result['confidence']
                            face_location = result['face_location']
                            
                            # Display result
                            st.markdown(f"""
                            <div class="actor-result">
                                <h3>🌟 {actor_name}</h3>
                                <span class="confidence-badge">
                                    {format_confidence_score(confidence)} Confidence
                                </span>
                                <br><br>
                                <a href="{generate_imdb_url(actor_name)}" target="_blank" class="imdb-button">
                                    📽️ View on IMDB
                                </a>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # Show additional actor info if available
                            actor_info = actor_db.get_actor_info(actor_name)
                            if actor_info:
                                st.markdown(f"""
                                <div class="feature-box">
                                    <strong>Known for:</strong> {actor_info.get('known_for', 'Various films')}
                                    <br>
                                    <strong>Genre:</strong> {actor_info.get('genre', 'Drama, Action')}
                                </div>
                                """, unsafe_allow_html=True)
                    else:
                        st.warning("😔 No recognized actors found in this image.")
                        st.markdown("""
                        <div class="feature-box">
                            <h4>💡 Tips for better results:</h4>
                            <ul>
                                <li>Ensure faces are clearly visible and well-lit</li>
                                <li>Try a different angle or higher resolution image</li>
                                <li>The actor might not be in our current database</li>
                                <li>Lower the confidence threshold in settings</li>
                            </ul>
                        </div>
                        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-box">
            <h4>🎭 How It Works</h4>
            <ol>
                <li><strong>Face Detection:</strong> AI scans your image for faces</li>
                <li><strong>Feature Analysis:</strong> Extracts unique facial characteristics</li>
                <li><strong>Database Matching:</strong> Compares against known actors</li>
                <li><strong>Result Display:</strong> Shows matches with confidence scores</li>
            </ol>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="feature-box">
            <h4>🌟 Current Database</h4>
            <p>Featuring popular actors from:</p>
            <ul>
                <li>Hollywood blockbusters</li>
                <li>Award-winning performances</li>
                <li>TV series stars</li>
                <li>International cinema</li>
            </ul>
            <p><small>Database size: {db_size} actors</small></p>
        </div>
        """.format(db_size=len(actor_db.known_actors)), unsafe_allow_html=True)
        
        # Stock photos for demonstration
        st.markdown("### 📷 Stock Photos")
        stock_photos = [
            "https://pixabay.com/get/g79c9bc954a8076188bc342526d266a1d27b687a7169c3f72a17556fedf4a3d9d5c447feb106fe752e99dafd9e3338534d24bb2d1de3a7d17071dfd34c8e43f14_1280.jpg",
            "https://pixabay.com/get/ga11e19cd8114ec7208dd42d531cdb2a6bbd925e85c49bf00950381b47514ee3cf7c5acc5d6e30f2399203a19da24399efb3907377462972d5122bd1c9e67df50_1280.jpg",
            "https://pixabay.com/get/gdccf41701249b110ed354665e306a713b4b4a952a88a676507e8659e91709c2247e80a9f9760488fe76ed449fec568ccc9443472e350dcb5637efaad922aab14_1280.jpg"
        ]
        
        for i, url in enumerate(stock_photos):
            with st.expander(f"Sample {i+1}"):
                st.image(url, use_column_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; padding: 2rem; color: #888;">
        <p>🎬 Cinematch - Making movie nights more interactive</p>
        <p><small>Powered by advanced facial recognition technology</small></p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
