import streamlit as st
from streamlit_option_menu import option_menu
from streamlit_lottie import st_lottie
import requests
from PIL import Image
import numpy as np
import io
import torch

# Import Local Modules
from src.text_module.model import DepressionDetector as TextDetector
from src.audio_module.model import AudioDepressionDetector as AudioDetector
from src.image_module.model import VisualDepressionDetector as VisualDetector

# --- Configuration ---
st.set_page_config(
    page_title="MindSense AI | Depression Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Helper Functions ---
@st.cache_data
def load_lottieurl(url: str):
    try:
        r = requests.get(url)
        if r.status_code != 200:
            return None
        return r.json()
    except:
        return None

@st.cache_resource
def load_text_model():
    return TextDetector()

@st.cache_resource
def load_audio_model():
    return AudioDetector()

@st.cache_resource
def load_visual_model():
    return VisualDetector()

# Load Assets (Lottie Models)
lottie_mental_health = load_lottieurl("https://lottie.host/5a8b756c-03d1-4325-83e9-74136bckvnz/70054466-419b-449a-9828-867675549062.json") # Placeholder URL, might fail gracefully
# Alternate reliable URL (Simulated here with a mental health related animation if the above fails or as primary)
# Actually, I'll use a known working URL for "Medical/Doctor" or generic:
lottie_doctor = load_lottieurl("https://assets9.lottiefiles.com/packages/lf20_cznnfzj3.json")
lottie_coding = load_lottieurl("https://assets5.lottiefiles.com/packages/lf20_fcfjwiyb.json")
lottie_brain = load_lottieurl("https://assets3.lottiefiles.com/packages/lf20_5njp3vgg.json")

# --- Custom CSS ---
st.markdown("""
<style>
    /* Global Styles */
    .main {
        background-color: #f8f9fa;
    }
    h1, h2, h3 {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        color: #2c3e50;
    }
    
    /* Custom Container for Results */
    .result-container {
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        margin: 20px 0;
        transition: transform 0.3s ease;
    }
    .result-container:hover {
        transform: translateY(-5px);
    }
    
    /* Button Styling */
    .stButton>button {
        width: 100%;
        border-radius: 25px;
        font-weight: 600;
        background-image: linear-gradient(to right, #4facfe 0%, #00f2fe 100%);
        border: none;
        color: white;
        padding: 0.6rem 1rem;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        box-shadow: 0 5px 15px rgba(0,242,254,0.4);
        transform: scale(1.02);
    }
    
    /* Text Area Styling */
    .stTextArea textarea {
        border-radius: 15px;
        border: 2px solid #e0e0e0;
        padding: 15px;
    }
    .stTextArea textarea:focus {
        border-color: #4facfe;
        box-shadow: 0 0 0 2px rgba(79, 172, 254, 0.2);
    }
</style>
""", unsafe_allow_html=True)

# --- Sidebar Navigation ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3062/3062634.png", width=80) 
    st.markdown("## MindSense AI")
    st.markdown("---")
    
    selected_module = option_menu(
        menu_title=None,
        options=["Dashboard", "Text Analysis", "Audio Analysis", "Visual Analysis"],
        icons=["house", "chat-text", "mic", "eye"],
        menu_icon="cast",
        default_index=0,
        styles={
            "container": {"padding": "5!important", "background-color": "#fafafa"},
            "icon": {"color": "#4facfe", "font-size": "18px"}, 
            "nav-link": {"font-size": "16px", "text-align": "left", "margin":"0px", "--hover-color": "#eee"},
            "nav-link-selected": {"background-color": "#4facfe"},
        }
    )
    
    st.markdown("---")
    st.info("💡 **Tip:** Combine multiple modals for better accuracy.")
    st.caption("v2.0 Enhanced Frontend")

# --- Main App Logic ---

# 1. Dashboard / Home
if selected_module == "Dashboard":
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.title("Welcome to MindSense AI 🧠")
        st.markdown("""
        ### Multimodal Depression Detection System
        
        This advanced AI system leverages deep learning to detect signs of depression through:
        
        - **📝 Text Analysis**: NLP processing of sentiment and linguistic markers.
        - **🎙️ Audio Analysis**: Vocal biomarkers and tone analysis.
        - **👁️ Visual Analysis**: Facial expression and micro-expression recognition.
        
        **Get Started:** Select a module from the sidebar to begin analysis.
        """)
        
        st.warning("⚠️ **Disclaimer:** This tool is for screening/educational purposes only and is **not** a diagnostic tool. Please consult a professional for medical advice.")

    with col2:
        if lottie_brain:
            st_lottie(lottie_brain, height=400, key="brain_anim")
        else:
            st.image("https://img.freepik.com/free-vector/mental-health-awareness-concept_23-2148514654.jpg", use_column_width=True)

# 2. Text Module
elif selected_module == "Text Analysis":
    st.title("📝 Text Sentiment Analysis")
    st.markdown("Analyze linguistic patterns and sentiment to detect emotional distress.")
    
    col_input, col_viz = st.columns([1.5, 1])
    
    with col_input:
        st.subheader("Input Text")
        user_text = st.text_area("How are you feeling today?", height=200, placeholder="Type your thoughts here... (e.g., 'I feel empty and tired all the time.')")
        
        analyze_btn = st.button("🔍 Analyze Text")
    
    with col_viz:
         if lottie_coding:
            st_lottie(lottie_coding, height=200, key="coding")
    
    if analyze_btn:
        if user_text:
            with st.spinner("Processing NLP Models..."):
                try:
                    # Lazy Load Model
                    model = load_text_model()
                    
                    # Predict
                    result = model.predict(user_text)[0]
                    label = result['label']
                    score = result['score']
                    
                    # Logic for display
                    if label in ['1 star', '2 stars']:
                        sentiment_color = "red"
                        sentiment_text = "High Distress Detected"
                        icon = "🌧️"
                    elif label == '3 stars':
                        sentiment_color = "orange"
                        sentiment_text = "Moderate / Neutral"
                        icon = "☁️"
                    else:
                        sentiment_color = "green"
                        sentiment_text = "Positive Outlook"
                        icon = "☀️"
                    
                    # Display Results
                    st.markdown("### Analysis Results")
                    res_col1, res_col2 = st.columns(2)
                    
                    with res_col1:
                        st.markdown(f"""
                        <div class="result-container" style="border-left: 5px solid {sentiment_color}; background-color: white;">
                            <h2 style="color: {sentiment_color};">{icon} {sentiment_text}</h2>
                            <p><strong>Primary Model Label:</strong> {label}</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                    with res_col2:
                        st.metric("Confidence Score", f"{score:.2%}")
                        st.progress(score, text="Model Confidence")
                        
                except Exception as e:
                    st.error(f"An error occurred: {e}")
        else:
            st.warning("Please enter text to analyze.")

# 3. Audio Module
elif selected_module == "Audio Analysis":
    st.title("🎙️ Audio Vocal Analysis")
    st.markdown("Detect subtle changes in vocal tone, pitch, and energy levels.")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        uploaded_file = st.file_uploader("Upload Audio (WAV)", type=['wav'])
        
        if uploaded_file:
            st.audio(uploaded_file, format='audio/wav')
            analyze_audio = st.button("🔍 Analyze Voice Pattern")
            
            if analyze_audio:
                with st.spinner("Extracting features (MFCCs, Chroma)..."):
                    try:
                        # Save temp
                        with open("temp_audio.wav", "wb") as f:
                            f.write(uploaded_file.getbuffer())
                        
                        # Load Model
                        model = load_audio_model()
                            
                        # Predict
                        result = model.predict("temp_audio.wav")
                        
                        if result:
                            label = result['label']
                            score = result['score']
                            all_scores = result['all_scores']
                            
                            # Interpretation
                            if label in ['sad', 'fear']:
                                status_color = "red"
                                status_text = "Depressive Indicators Found"
                            elif label == 'neutral':
                                status_color = "orange"
                                status_text = "Neutral / Flat"
                            else:
                                status_color = "green"
                                status_text = "Healthy / Energetic"

                            # Store result for display
                            st.session_state.audio_result = (label, score, status_color, status_text, all_scores)
                            st.error("Processing failed.")
                            
                    except Exception as e:
                        import traceback
                        st.error(f"Error: {e}")
                        st.text(traceback.format_exc())

    with col2:
        if 'audio_result' in st.session_state and uploaded_file:
            label, score, color, text, all_scores = st.session_state.audio_result
            
            st.markdown(f"""
            <div class="result-container" style="border-top: 5px solid {color}; background-color: white;">
                <h3 style="color: {color};">{text}</h3>
                <h1>{label.upper()}</h1>
                <p>Confidence: <strong>{score:.4f}</strong></p>
            </div>
            """, unsafe_allow_html=True)
            
            st.subheader("Emotion Probability Breakdown")
            # Handle dictionary format from Audio Model
            if isinstance(all_scores, dict):
                for emotion, prob in all_scores.items():
                    st.text(f"{emotion.title()} ({prob:.2f})")
                    st.progress(float(prob))
            # Handle list format (if updated in future or consistent with other mods)
            elif isinstance(all_scores, list):
                 for item in all_scores:
                      st.text(f"{item['label'].title()} ({item['score']:.2f})")
                      st.progress(item['score'])

# 4. Visual Module
elif selected_module == "Visual Analysis":
    st.title("👁️ Visual Expression Analysis")
    st.markdown("Identify facial expressions indicative of depressive states.")
    
    col_img, col_res = st.columns([1, 1])
    
    with col_img:
        uploaded_image = st.file_uploader("Upload Face Image", type=['jpg', 'jpeg', 'png'])
        
        if uploaded_image:
            image = Image.open(uploaded_image)
            st.image(image, caption='Input Image', use_column_width=True)
            
            analyze_visual = st.button("🔍 Analyze Expression")

    with col_res:
        if uploaded_image and analyze_visual:
            with st.spinner("Scanning facial landmarks..."):
                try:
                    # Save temp
                    image.convert("RGB").save("temp_image.jpg")
                    
                    # Load Model
                    model = load_visual_model()
                        
                    # Predict
                    result = model.predict("temp_image.jpg")
                    
                    if result:
                        label = result['label']
                        score = result['score']
                        all_scores = result['all_scores']
                        
                        # Refined Interpretation
                        if label in ['sadness', 'fear', 'disgust', 'anger']:
                            res_color = "red"
                            res_msg = f"Distress / Negative Emotion ({label.title()})"
                        elif label == 'neutral':
                            res_color = "orange"
                            res_msg = "Neutral / Flat Affect"
                        elif label in ['happiness', 'surprise']:
                            res_color = "green"
                            res_msg = "Positive / Active Expression"
                        else:
                            res_color = "gray"
                            res_msg = "Uncertain"

                        st.markdown(f"""
                        <div class="result-container" style="background-color: white; border-right: 10px solid {res_color}; padding: 30px;">
                            <h2 style="margin:0; color: {res_color};">{label.title()}</h2>
                            <p style="font-size: 1.2rem; color: #666;">Interpretation: {res_msg}</p>
                            <hr>
                            <p>Confidence Score: <span style="font-size: 1.5rem; font-weight: bold;">{score:.2%}</span></p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        st.subheader("Full Emotion Breakdown")
                        # Display all probabilities
                        # all_scores is a list of dicts from the pipeline: [{'score': 0.9, 'label': 'sadness'}, ...]
                        for item in all_scores:
                             st.text(f"{item['label'].title()} ({item['score']:.2f})")
                             st.progress(item['score'])
                        
                    else:
                        st.error("No face detected or analysis failed.")
                        
                except Exception as e:
                    st.error(f"Error: {e}")
        elif not uploaded_image:
            if lottie_doctor:
                st_lottie(lottie_doctor, height=300, key="doctor")
            else:
                 st.info("Upload an image to start.")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666;'>
        <p>Built with ❤️ by MindSense Team | Powered by PyTorch & Transformers</p>
    </div>
    """,
    unsafe_allow_html=True
)
