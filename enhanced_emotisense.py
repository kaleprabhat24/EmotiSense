# EmotiSense - Next-Gen Mental Health Detection with Advanced UI

import streamlit as st
import base64
import joblib
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import string
import os
from datetime import datetime
import pandas as pd
import json

# ---------------------------
# Page config
# ---------------------------
st.set_page_config(
    page_title="EmotiSense | AI Mental Health Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------
# Session state for emotion history
# ---------------------------
if 'emotion_history' not in st.session_state:
    st.session_state.emotion_history = []
if 'analysis_count' not in st.session_state:
    st.session_state.analysis_count = 0
if 'predictions_data' not in st.session_state:
    st.session_state.predictions_data = []

# ---------------------------
# Background helper
# ---------------------------
def add_bg_from_local(image_file):
    if not os.path.exists(image_file):
        return
    with open(image_file, "rb") as file:
        encoded_string = base64.b64encode(file.read()).decode()
        st.markdown(
            f"""
            <style>
            .stApp {{
                background-image: url("data:image/png;base64,{encoded_string}");
                background-size: cover;
                background-position: center;
                background-attachment: fixed;
            }}
            </style>
            """,
            unsafe_allow_html=True,
        )

add_bg_from_local("background.jpg")

# ---------------------------
# Advanced Custom CSS - ALL TEXT WHITE
# ---------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800;900&family=Inter:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif;
        color: white !important;
    }
    
    /* Force all text to be white */
    p, span, div, label, h1, h2, h3, h4, h5, h6, li, a {
        color: white !important;
    }
    
    /* Widget labels white */
    [data-testid="stWidgetLabel"] p {
        color: white !important;
    }
    
    /* Markdown text white */
    [data-testid="stMarkdownContainer"] p {
        color: white !important;
    }
    
    /* Animated gradient background */
    .main-header {
        background: linear-gradient(-45deg, #ee7752, #e73c7e, #23a6d5, #23d5ab);
        background-size: 400% 400%;
        animation: gradient 15s ease infinite;
        padding: 30px;
        border-radius: 20px;
        margin-bottom: 30px;
        box-shadow: 0 15px 40px rgba(0,0,0,0.3);
    }
    
    @keyframes gradient {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    .title {
        font-size: 56px;
        font-weight: 900;
        text-align: center;
        color: white !important;
        margin-bottom: 8px;
        text-shadow: 2px 2px 8px rgba(0,0,0,0.3);
        letter-spacing: -1px;
    }
    
    .subtitle {
        text-align: center;
        color: rgba(255,255,255,0.95) !important;
        font-size: 18px;
        font-weight: 300;
        margin-bottom: 0;
    }
    
    /* Glass morphism cards */
    .glass-card {
        background: rgba(255,255,255,0.08);
        padding: 25px;
        border-radius: 20px;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255,255,255,0.1);
        transition: all 0.3s ease;
    }
    
    .glass-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 40px rgba(0,0,0,0.4);
    }
    
    .glass-card h3 {
        color: white !important;
        margin-bottom: 15px;
    }
    
    /* Input styling */
    .stTextArea>div>textarea {
        border-radius: 15px !important;
        padding: 15px !important;
        border: 2px solid rgba(255,255,255,0.15) !important;
        background: rgba(255,255,255,0.05) !important;
        color: #ffffff !important;
        font-size: 16px !important;
        transition: all 0.3s ease !important;
    }
    
    .stTextArea>div>textarea:focus {
        border-color: #23a6d5 !important;
        box-shadow: 0 0 20px rgba(35,166,213,0.3) !important;
    }
    
    /* Button styling */
    div.stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white !important;
        border-radius: 15px;
        padding: 12px 28px;
        font-weight: 700;
        font-size: 16px;
        border: none;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102,126,234,0.4);
        width: 100%;
    }
    
    div.stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102,126,234,0.6);
    }
    
    /* Download button styling */
    div.stDownloadButton>button {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white !important;
        border-radius: 12px;
        padding: 10px 20px;
        font-weight: 600;
        border: none;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(17,153,142,0.4);
    }
    
    div.stDownloadButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(17,153,142,0.6);
    }
    
    /* Copy button styling */
    .copy-btn {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        border: none;
        padding: 10px 20px;
        border-radius: 12px;
        cursor: pointer;
        font-weight: 600;
        font-size: 14px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(240,147,251,0.4);
    }
    
    .copy-btn:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(240,147,251,0.6);
    }
    
    /* Result card with emotion-specific animations */
    .result-card {
        text-align: center;
        padding: 30px;
        border-radius: 20px;
        font-weight: 800;
        font-size: 32px;
        margin: 20px 0;
        box-shadow: 0 10px 30px rgba(0,0,0,0.3);
        animation: fadeInScale 0.5s ease;
    }
    
    @keyframes fadeInScale {
        from {
            opacity: 0;
            transform: scale(0.9);
        }
        to {
            opacity: 1;
            transform: scale(1);
        }
    }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, rgba(255,255,255,0.1) 0%, rgba(255,255,255,0.05) 100%);
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.1);
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        transform: scale(1.05);
        border-color: rgba(255,255,255,0.3);
    }
    
    .metric-value {
        font-size: 36px;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .metric-label {
        font-size: 14px;
        color: rgba(255,255,255,0.9) !important;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 5px;
    }
    
    /* Info boxes */
    .info-box {
        background: rgba(35,166,213,0.15);
        border-left: 4px solid #23a6d5;
        padding: 15px 20px;
        border-radius: 10px;
        margin: 15px 0;
        color: rgba(255,255,255,0.9) !important;
    }
    
    .warning-box {
        background: rgba(238,119,82,0.15);
        border-left: 4px solid #ee7752;
        padding: 15px 20px;
        border-radius: 10px;
        margin: 15px 0;
        color: rgba(255,255,255,0.9) !important;
    }
    
    /* Recent predictions panel */
    .recent-prediction {
        background: rgba(255,255,255,0.05);
        padding: 12px;
        border-radius: 10px;
        margin: 8px 0;
        border-left: 3px solid;
        transition: all 0.2s ease;
    }
    
    .recent-prediction:hover {
        background: rgba(255,255,255,0.1);
        transform: translateX(5px);
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(102,126,234,0.15) 0%, rgba(118,75,162,0.15) 100%);
        backdrop-filter: blur(10px);
    }
    
    [data-testid="stSidebar"] * {
        color: white !important;
    }
    
    .sidebar-content {
        padding: 20px;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        color: white !important;
        background-color: rgba(255,255,255,0.1);
        border-radius: 8px;
        padding: 8px 16px;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: rgba(102,126,234,0.3);
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Responsive design */
    @media (max-width: 768px) {
        .title {
            font-size: 36px;
        }
        .subtitle {
            font-size: 14px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------
# Copy to clipboard function
# ---------------------------
def create_copy_button(text_to_copy, button_text="📋 Copy Result"):
    """Create a copy-to-clipboard button using JavaScript"""
    button_id = f"copy_btn_{hash(text_to_copy)}"
    button_html = f"""
    <button class="copy-btn" id="{button_id}" onclick="copyToClipboard_{button_id}()">
        {button_text}
    </button>
    <script>
    function copyToClipboard_{button_id}() {{
        const text = `{text_to_copy}`;
        navigator.clipboard.writeText(text).then(function() {{
            document.getElementById("{button_id}").innerHTML = "✓ Copied!";
            setTimeout(function() {{
                document.getElementById("{button_id}").innerHTML = "{button_text}";
            }}, 2000);
        }}, function(err) {{
            console.error('Could not copy text: ', err);
        }});
    }}
    </script>
    """
    st.markdown(button_html, unsafe_allow_html=True)

# ---------------------------
# Header with animated gradient
# ---------------------------
st.markdown(
    """
    <div class='main-header'>
        <h1 class='title'>🧠 EmotiSense</h1>
        <div class='subtitle'>AI-Powered Mental Health Detection from Social Media Posts</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------
# Load model + vectorizer + encoder
# ---------------------------
MODEL_FN = "mental_health_model.pkl"
VECT_FN = "vectorizer.pkl"
ENC_FN = "label_encoder.pkl"

model = None
vectorizer = None
label_encoder = None
load_errors = []

try:
    model = joblib.load(MODEL_FN)
except Exception as e:
    load_errors.append(f"Model load error: {e}")

try:
    vectorizer = joblib.load(VECT_FN)
except Exception as e:
    load_errors.append(f"Vectorizer load error: {e}")

try:
    label_encoder = joblib.load(ENC_FN)
except Exception as e:
    load_errors.append(f"Label encoder load error: {e}")

if load_errors:
    st.error("⚠️ Error loading saved files. Make sure these files exist in the app folder:")
    for err in load_errors:
        st.write("- " + err)
    st.stop()

# ---------------------------
# Simple text cleaning
# ---------------------------
def clean_text_basic(text: str) -> str:
    text = str(text).lower()
    text = ''.join(ch for ch in text if ch not in string.punctuation)
    text = " ".join(text.split())
    return text

# ---------------------------
# Emotion metadata
# ---------------------------
emotion_metadata = {
    "joy": {
        "color": "#FFD166",
        "emoji": "😊",
        "description": "Positive emotional state characterized by happiness and contentment",
        "keywords": ["happy", "delighted", "pleased", "cheerful"]
    },
    "happy": {
        "color": "#FFD166",
        "emoji": "😊",
        "description": "Positive emotional state characterized by happiness and contentment",
        "keywords": ["joyful", "delighted", "pleased", "cheerful"]
    },
    "sadness": {
        "color": "#74b9ff",
        "emoji": "😢",
        "description": "Emotional state of sorrow or unhappiness",
        "keywords": ["depressed", "unhappy", "melancholy", "down"]
    },
    "sad": {
        "color": "#74b9ff",
        "emoji": "😢",
        "description": "Emotional state of sorrow or unhappiness",
        "keywords": ["depressed", "unhappy", "melancholy", "down"]
    },
    "anger": {
        "color": "#ff6b6b",
        "emoji": "😡",
        "description": "Strong feeling of displeasure or hostility",
        "keywords": ["furious", "irritated", "annoyed", "frustrated"]
    },
    "angry": {
        "color": "#ff6b6b",
        "emoji": "😡",
        "description": "Strong feeling of displeasure or hostility",
        "keywords": ["furious", "irritated", "annoyed", "frustrated"]
    },
    "fear": {
        "color": "#b08cff",
        "emoji": "😨",
        "description": "Emotional response to perceived threat or danger",
        "keywords": ["anxious", "worried", "scared", "terrified"]
    },
    "surprise": {
        "color": "#9be7b7",
        "emoji": "😲",
        "description": "Unexpected emotional reaction to sudden events",
        "keywords": ["shocked", "amazed", "astonished", "startled"]
    },
    "love": {
        "color": "#ff9ccf",
        "emoji": "❤️",
        "description": "Intense feeling of affection and care",
        "keywords": ["affection", "adoration", "devotion", "fondness"]
    },
    "neutral": {
        "color": "#cbd5e1",
        "emoji": "😐",
        "description": "Balanced emotional state without strong feelings",
        "keywords": ["calm", "composed", "balanced", "steady"]
    }
}

# ---------------------------
# Sidebar with statistics and info
# ---------------------------
with st.sidebar:
    st.markdown("### 📊 Session Statistics")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f"""
            <div class='metric-card'>
                <div class='metric-value'>{st.session_state.analysis_count}</div>
                <div class='metric-label'>Analyses</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    
    with col2:
        unique_emotions = len(set([h['emotion'] for h in st.session_state.emotion_history]))
        st.markdown(
            f"""
            <div class='metric-card'>
                <div class='metric-value'>{unique_emotions}</div>
                <div class='metric-label'>Emotions</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    
    st.markdown("---")
    
    # NEW: Recent Predictions Panel
    st.markdown("### 📜 Recent Predictions")
    if st.session_state.emotion_history:
        recent_count = min(5, len(st.session_state.emotion_history))
        for i in range(recent_count):
            h = st.session_state.emotion_history[-(i+1)]
            emotion_data = emotion_metadata.get(h['emotion'].lower(), {})
            color = emotion_data.get('color', '#9aa4b2')
            emoji = emotion_data.get('emoji', '🤔')
            
            st.markdown(
                f"""
                <div class='recent-prediction' style='border-left-color: {color};'>
                    <div style='font-size:18px;'>{emoji} <b>{h['emotion'].upper()}</b></div>
                    <div style='font-size:12px; color:rgba(255,255,255,0.7);'>
                        {h['timestamp']} • {h['confidence']:.1f}% confidence
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
    else:
        st.info("No predictions yet. Analyze some text to see history!")
    
    st.markdown("---")
    
    # NEW: Export Predictions to CSV
    if st.session_state.predictions_data:
        st.markdown("### 💾 Export Data")
        df_export = pd.DataFrame(st.session_state.predictions_data)
        csv = df_export.to_csv(index=False).encode('utf-8')
        
        st.download_button(
            label="📥 Download All Predictions (CSV)",
            data=csv,
            file_name=f'emotisense_predictions_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv',
            mime='text/csv',
            help="Download complete history of all your predictions"
        )
        
        # NEW: Export as JSON option
        json_data = json.dumps(st.session_state.predictions_data, indent=2)
        st.download_button(
            label="📥 Download as JSON",
            data=json_data,
            file_name=f'emotisense_predictions_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json',
            mime='application/json',
            help="Download predictions in JSON format"
        )
    
    st.markdown("---")
    
    st.markdown("### 🎯 About EmotiSense")
    st.markdown(
        """
        <div class='info-box'>
        EmotiSense uses advanced machine learning to detect emotional states from text, 
        helping identify potential mental health concerns through social media analysis.
        </div>
        """,
        unsafe_allow_html=True
    )
    
    st.markdown("### 🔬 Key Features")
    st.markdown("""
    - **Real-time Analysis**: Instant emotion detection
    - **3D Visualization**: Interactive confidence mapping
    - **Emotion Tracking**: Historical pattern analysis
    - **ML-Powered**: Trained on social media data
    - **Export Data**: Download predictions as CSV/JSON
    - **Copy & Share**: One-click result sharing
    """)
    
    st.markdown("---")
    
    col_clear1, col_clear2 = st.columns(2)
    with col_clear1:
        if st.button("🗑️ Clear History"):
            st.session_state.emotion_history = []
            st.session_state.analysis_count = 0
            st.session_state.predictions_data = []
            st.rerun()
    
    with col_clear2:
        if st.button("🔄 Reset All"):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()
    
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align:center; color:rgba(255,255,255,0.6); font-size:12px;'>
        <b>Disclaimer:</b> This tool is for educational purposes. 
        Not a substitute for professional mental health diagnosis.
        </div>
        """,
        unsafe_allow_html=True
    )

# ---------------------------
# Main content area
# ---------------------------
col_left, col_right = st.columns([1.2, 1])

with col_left:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("<h3 style='color: white !important;'>💬 Enter Your Text</h3>", unsafe_allow_html=True)
    user_text = st.text_area(
        "Enter Your Text",
        height=180,
        placeholder="Type or paste a social media post, tweet, or any text to analyze emotional content...\n\nExample: 'I'm feeling really anxious about my upcoming exams. Can't sleep and constantly worried.'",
        label_visibility="collapsed",
        key="user_text_input"
    )
    
    col_btn1, col_btn2, col_btn3 = st.columns([2, 1, 1])
    with col_btn1:
        predict = st.button("🔍 Analyze Emotion", use_container_width=True)
    with col_btn2:
        st.selectbox("Model", ["ML Model"], label_visibility="collapsed", key="model_select")
    with col_btn3:
        show_insights = st.checkbox("Insights", value=True, key="insights_check")
    
    st.markdown("</div>", unsafe_allow_html=True)

with col_right:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("<h3 style='color: white !important;'>💡 Quick Tips</h3>", unsafe_allow_html=True)
    st.markdown("""
    - Write naturally as you would on social media
    - Longer text provides more accurate analysis
    - Try different emotional contexts
    - Check the 3D visualization below
    - Export your results for future reference
    """)
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------
# Prediction and visualization
# ---------------------------
if predict:
    if not user_text or user_text.strip() == "":
        st.warning("⚠️ Please enter some text to analyze.")
    else:
        with st.spinner("🧠 Analyzing emotional content..."):
            # Clean text
            cleaned = clean_text_basic(user_text)
            
            # Vectorize
            try:
                x = vectorizer.transform([cleaned])
            except Exception as e:
                st.error(f"Vectorizer error: {e}")
                st.stop()
            
            # Predict
            try:
                pred_encoded = model.predict(x)
                try:
                    pred_label = label_encoder.inverse_transform(pred_encoded)[0]
                except Exception:
                    pred_label = str(pred_encoded[0])
            except Exception as e:
                st.error(f"Prediction error: {e}")
                st.stop()
            
            # Get probabilities
            confidence = None
            proba = None
            if hasattr(model, "predict_proba"):
                try:
                    proba = model.predict_proba(x)[0]
                    confidence = float(np.max(proba) * 100)
                except Exception:
                    confidence = None
            
            # Update session state with full prediction data
            timestamp = datetime.now()
            st.session_state.analysis_count += 1
            st.session_state.emotion_history.append({
                'emotion': pred_label,
                'confidence': confidence,
                'timestamp': timestamp.strftime("%H:%M:%S"),
                'text_length': len(user_text)
            })
            
            # NEW: Store complete prediction data for CSV export
            prediction_record = {
                'timestamp': timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                'text': user_text[:100] + "..." if len(user_text) > 100 else user_text,
                'emotion': pred_label,
                'confidence': f"{confidence:.2f}" if confidence else "N/A",
                'text_length': len(user_text),
                'word_count': len(user_text.split())
            }
            
            # Add probabilities for all emotions
            if proba is not None:
                labels = list(label_encoder.classes_)
                for i, label in enumerate(labels):
                    prediction_record[f'prob_{label}'] = f"{proba[i]*100:.2f}"
            
            st.session_state.predictions_data.append(prediction_record)
            
            # Get emotion metadata
            emotion_data = emotion_metadata.get(pred_label.lower(), {
                "color": "#9aa4b2",
                "emoji": "🤔",
                "description": "Unknown emotional state",
                "keywords": []
            })
            
            # Display result
            st.markdown("---")
            st.markdown(
                f"""
                <div class='result-card' style='background:{emotion_data['color']}; color:#0b1a1e;'>
                    <div style='font-size:48px;'>{emotion_data['emoji']}</div>
                    <div>Detected Emotion: {pred_label.upper()}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            
            # NEW: Copy and Share buttons
            st.markdown("<br>", unsafe_allow_html=True)
            col_action1, col_action2, col_action3 = st.columns([1, 1, 1])
            
            with col_action1:
                # Create shareable result text
                share_text = f"EmotiSense Analysis:\n\nEmotion: {pred_label.upper()} {emotion_data['emoji']}\nConfidence: {confidence:.1f}%\nText: '{user_text[:50]}...'\n\nAnalyzed with EmotiSense AI"
                create_copy_button(share_text, "📋 Copy Result")
            
            with col_action2:
                # Share on social media format
                social_share = f"I just analyzed my emotions with #EmotiSense! Result: {pred_label.upper()} {emotion_data['emoji']} ({confidence:.1f}% confidence)"
                create_copy_button(social_share, "🐦 Share Format")
            
            with col_action3:
                # Technical details
                tech_details = f"Emotion: {pred_label}\nConfidence: {confidence:.2f}%\nChars: {len(user_text)}\nWords: {len(user_text.split())}\nTime: {timestamp.strftime('%Y-%m-%d %H:%M:%S')}"
                create_copy_button(tech_details, "📊 Tech Details")
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Metrics row
            if confidence:
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.markdown(
                        f"""
                        <div class='metric-card'>
                            <div class='metric-value'>{confidence:.1f}%</div>
                            <div class='metric-label'>Confidence</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                
                with col2:
                    st.markdown(
                        f"""
                        <div class='metric-card'>
                            <div class='metric-value'>{len(user_text)}</div>
                            <div class='metric-label'>Characters</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                
                with col3:
                    words = len(user_text.split())
                    st.markdown(
                        f"""
                        <div class='metric-card'>
                            <div class='metric-value'>{words}</div>
                            <div class='metric-label'>Words</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                
                with col4:
                    st.markdown(
                        f"""
                        <div class='metric-card'>
                            <div class='metric-value'>{st.session_state.analysis_count}</div>
                            <div class='metric-label'>Total Scans</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
            
            # Show insights
            if show_insights and emotion_data:
                st.markdown(
                    f"""
                    <div class='info-box'>
                        <b>📖 About {pred_label.capitalize()}:</b><br>
                        {emotion_data['description']}<br><br>
                        <b>Related terms:</b> {', '.join(emotion_data['keywords'])}
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            
            # Visualizations
            if proba is not None:
                labels = list(label_encoder.classes_)
                probs_dict = dict(zip(labels, (proba * 100).round(2)))
                
                st.markdown("---")
                st.markdown("### 📊 Advanced Visualizations")
                
                tab1, tab2, tab3, tab4 = st.tabs(["🎯 Confidence Gauge", "📈 Probability Distribution", "🌐 3D Emotion Space", "📉 Emotion History"])
                
                with tab1:
                    # Gauge chart for confidence
                    fig_gauge = go.Figure(go.Indicator(
                        mode="gauge+number+delta",
                        value=confidence,
                        domain={'x': [0, 1], 'y': [0, 1]},
                        title={'text': f"Confidence Level - {pred_label.upper()}", 'font': {'size': 24, 'color': 'white'}},
                        delta={'reference': 70, 'increasing': {'color': "#9be7b7"}},
                        gauge={
                            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "white"},
                            'bar': {'color': emotion_data['color']},
                            'bgcolor': "rgba(255,255,255,0.1)",
                            'borderwidth': 2,
                            'bordercolor': "white",
                            'steps': [
                                {'range': [0, 50], 'color': 'rgba(255,107,107,0.3)'},
                                {'range': [50, 75], 'color': 'rgba(255,209,102,0.3)'},
                                {'range': [75, 100], 'color': 'rgba(155,231,183,0.3)'}
                            ],
                            'threshold': {
                                'line': {'color': "white", 'width': 4},
                                'thickness': 0.75,
                                'value': confidence
                            }
                        }
                    ))
                    
                    fig_gauge.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        font={'color': "white", 'family': "Poppins"},
                        height=400
                    )
                    
                    st.plotly_chart(fig_gauge, use_container_width=True)
                
                with tab2:
                    # Enhanced horizontal bar chart
                    fig_bar = go.Figure()
                    
                    colors = [emotion_metadata.get(label.lower(), {}).get('color', '#9aa4b2') for label in labels]
                    
                    fig_bar.add_trace(go.Bar(
                        y=labels,
                        x=[probs_dict[l] for l in labels],
                        orientation='h',
                        marker=dict(
                            color=colors,
                            line=dict(color='rgba(255,255,255,0.3)', width=2)
                        ),
                        text=[f"{probs_dict[l]:.1f}%" for l in labels],
                        textposition='outside',
                        hovertemplate='<b>%{y}</b><br>Probability: %{x:.2f}%<extra></extra>'
                    ))
                    
                    fig_bar.update_layout(
                        title=dict(
                            text="Emotion Probability Distribution",
                            font=dict(size=20, color='white', family='Poppins')
                        ),
                        xaxis=dict(
                            title="Probability (%)",
                            range=[0, 105],
                            gridcolor='rgba(255,255,255,0.1)',
                            color='white'
                        ),
                        yaxis=dict(
                            title="Emotions",
                            gridcolor='rgba(255,255,255,0.1)',
                            color='white'
                        ),
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0.05)',
                        font=dict(color='white', family='Poppins'),
                        height=400,
                        hovermode='closest'
                    )
                    
                    st.plotly_chart(fig_bar, use_container_width=True)
                
                with tab3:
                    # 3D scatter plot showing emotion space
                    top_3_indices = np.argsort(proba)[-3:][::-1]
                    
                    fig_3d = go.Figure()
                    
                    # Add all emotions as scatter points
                    for i, (label, prob) in enumerate(probs_dict.items()):
                        size = prob * 0.8 + 10
                        
                        fig_3d.add_trace(go.Scatter3d(
                            x=[i],
                            y=[prob],
                            z=[confidence if i == np.argmax(proba) else prob * 0.8],
                            mode='markers+text',
                            name=label,
                            marker=dict(
                                size=size,
                                color=emotion_metadata.get(label.lower(), {}).get('color', '#9aa4b2'),
                                opacity=0.8 if i in top_3_indices else 0.4,
                                line=dict(color='white', width=2)
                            ),
                            text=[emotion_metadata.get(label.lower(), {}).get('emoji', '🤔')],
                            textposition='top center',
                            textfont=dict(size=20),
                            hovertemplate=f'<b>{label}</b><br>Probability: {prob:.1f}%<extra></extra>'
                        ))
                    
                    fig_3d.update_layout(
                        title=dict(
                            text="3D Emotion Confidence Space",
                            font=dict(size=20, color='white', family='Poppins')
                        ),
                        scene=dict(
                            xaxis=dict(
                                title="Emotion Index",
                                backgroundcolor='rgba(0,0,0,0)',
                                gridcolor='rgba(255,255,255,0.1)',
                                showbackground=True,
                                color='white'
                            ),
                            yaxis=dict(
                                title="Probability (%)",
                                backgroundcolor='rgba(0,0,0,0)',
                                gridcolor='rgba(255,255,255,0.1)',
                                showbackground=True,
                                color='white'
                            ),
                            zaxis=dict(
                                title="Confidence Level",
                                backgroundcolor='rgba(0,0,0,0)',
                                gridcolor='rgba(255,255,255,0.1)',
                                showbackground=True,
                                color='white'
                            ),
                            bgcolor='rgba(0,0,0,0.05)'
                        ),
                        paper_bgcolor='rgba(0,0,0,0)',
                        font=dict(color='white', family='Poppins'),
                        height=600,
                        showlegend=True,
                        legend=dict(
                            bgcolor='rgba(255,255,255,0.1)',
                            bordercolor='rgba(255,255,255,0.3)',
                            borderwidth=1,
                            font=dict(color='white')
                        )
                    )
                    
                    st.plotly_chart(fig_3d, use_container_width=True)
                
                with tab4:
                    # Emotion history tracking
                    if len(st.session_state.emotion_history) > 1:
                        history_df = {
                            'Analysis': list(range(1, len(st.session_state.emotion_history) + 1)),
                            'Emotion': [h['emotion'] for h in st.session_state.emotion_history],
                            'Confidence': [h['confidence'] if h['confidence'] else 0 for h in st.session_state.emotion_history],
                            'Time': [h['timestamp'] for h in st.session_state.emotion_history]
                        }
                        
                        fig_history = go.Figure()
                        
                        fig_history.add_trace(go.Scatter(
                            x=history_df['Analysis'],
                            y=history_df['Confidence'],
                            mode='lines+markers',
                            name='Confidence Trend',
                            line=dict(color='#667eea', width=3),
                            marker=dict(
                                size=12,
                                color=[emotion_metadata.get(e.lower(), {}).get('color', '#9aa4b2') for e in history_df['Emotion']],
                                line=dict(color='white', width=2)
                            ),
                            text=history_df['Emotion'],
                            hovertemplate='<b>Analysis %{x}</b><br>Emotion: %{text}<br>Confidence: %{y:.1f}%<extra></extra>'
                        ))
                        
                        fig_history.update_layout(
                            title=dict(
                                text="Emotion Journey - Confidence Over Time",
                                font=dict(size=20, color='white', family='Poppins')
                            ),
                            xaxis=dict(
                                title="Analysis Number",
                                gridcolor='rgba(255,255,255,0.1)',
                                color='white'
                            ),
                            yaxis=dict(
                                title="Confidence (%)",
                                range=[0, 105],
                                gridcolor='rgba(255,255,255,0.1)',
                                color='white'
                            ),
                            paper_bgcolor='rgba(0,0,0,0)',
                            plot_bgcolor='rgba(0,0,0,0.05)',
                            font=dict(color='white', family='Poppins'),
                            height=400
                        )
                        
                        st.plotly_chart(fig_history, use_container_width=True)
                        
                        # Emotion distribution pie chart
                        emotion_counts = {}
                        for h in st.session_state.emotion_history:
                            emotion_counts[h['emotion']] = emotion_counts.get(h['emotion'], 0) + 1
                        
                        fig_pie = go.Figure(data=[go.Pie(
                            labels=list(emotion_counts.keys()),
                            values=list(emotion_counts.values()),
                            hole=0.4,
                            marker=dict(
                                colors=[emotion_metadata.get(e.lower(), {}).get('color', '#9aa4b2') for e in emotion_counts.keys()],
                                line=dict(color='white', width=2)
                            ),
                            textinfo='label+percent',
                            textfont=dict(size=14, color='white'),
                            hovertemplate='<b>%{label}</b><br>Count: %{value}<br>Percentage: %{percent}<extra></extra>'
                        )])
                        
                        fig_pie.update_layout(
                            title=dict(
                                text="Emotion Distribution",
                                font=dict(size=20, color='white', family='Poppins')
                            ),
                            paper_bgcolor='rgba(0,0,0,0)',
                            font=dict(color='white', family='Poppins'),
                            height=400,
                            showlegend=True,
                            legend=dict(
                                bgcolor='rgba(255,255,255,0.1)',
                                bordercolor='rgba(255,255,255,0.3)',
                                borderwidth=1,
                                font=dict(color='white')
                            )
                        )
                        
                        st.plotly_chart(fig_pie, use_container_width=True)
                    else:
                        st.info("📊 Analyze more texts to see your emotion journey and patterns!")
            else:
                st.markdown(
                    """
                    <div class='warning-box'>
                        <b>⚠️ Limited Analysis:</b> This model doesn't provide probability scores. 
                        Consider retraining with a model that supports predict_proba() for detailed insights.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

# ---------------------------
# Footer
# ---------------------------
st.markdown("---")
col_f1, col_f2, col_f3 = st.columns([1, 2, 1])

with col_f2:
    st.markdown(
        """
        <div style='text-align:center; padding:20px;'>
            <p style='color:rgba(255,255,255,0.6); font-size:12px; margin-bottom:8px;'>
                <b>Required Files:</b> mental_health_model.pkl • vectorizer.pkl • label_encoder.pkl
            </p>
            <p style='color:rgba(255,255,255,0.9); font-size:16px;'>
                Built with ❤️ and 🧠 by <b>Prabhat Kale</b>
            </p>
            <p style='color:rgba(255,255,255,0.6); font-size:11px;'>
                EmotiSense v3.0 Enhanced • 2025 • Powered by Machine Learning
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )
