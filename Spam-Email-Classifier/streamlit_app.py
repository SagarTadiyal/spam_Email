import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import time
import base64
import os

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Spam Email Classifier | AI Security",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- THEME MANAGEMENT ---
if 'theme' not in st.session_state:
    st.session_state.theme = 'dark'

# --- LOGO HELPER ---
def get_base64_image(image_path):
    if os.path.exists(image_path):
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    return None

LOGO_PATH = "logo.png"
logo_base64 = get_base64_image(LOGO_PATH)

# SVG Fallback
svg_fallback = """
<svg width="60" height="60" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
    <path d="M12 2L3 7V12C3 17.41 6.84 22.41 12 24C17.16 22.41 21 17.41 21 12V7L12 2Z" fill="url(#grad1)" />
    <defs><linearGradient id="grad1" x1="0%" y1="0%" x2="100%" y2="100%"><stop offset="0%" style="stop-color:#6a11cb;stop-opacity:1" /><stop offset="100%" style="stop-color:#2575fc;stop-opacity:1" /></linearGradient></defs>
</svg>
"""

# --- CSS FIXES ---
st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    .stApp {{
        background: {"radial-gradient(circle at top right, #1a1c2c, #0d0e14)" if st.session_state.theme == 'dark' else "linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%)"};
        color: {"#e0e0e0" if st.session_state.theme == 'dark' else "#2d3436"};
        font-family: 'Inter', sans-serif;
    }}

    /* HIDE DEPLOY BUTTON */
    .stDeployButton {{ display: none !important; }}
    [data-testid="stHeader"] {{ background: rgba(0,0,0,0); }}
    footer {{ visibility: hidden; }}

    .header-container {{
        display: flex; align-items: center; justify-content: space-between;
        padding: 1rem 3rem; margin-bottom: 2rem;
        background: rgba(255,255,255,0.05); backdrop-filter: blur(20px);
        border-bottom: 1px solid rgba(255,255,255,0.1); border-radius: 0 0 20px 20px;
    }}

    .logo-img {{ height: 60px; width: 60px; border-radius: 50%; object-fit: cover; border: 2px solid #6a11cb; background: white; }}

    .main-title {{
        font-size: 2.5rem; font-weight: 800;
        background: linear-gradient(90deg, #6a11cb 0%, #2575fc 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }}

    .glass-card {{
        background: rgba(255,255,255,{"0.05" if st.session_state.theme == 'dark' else "0.7"});
        backdrop-filter: blur(15px); border-radius: 24px;
        border: 1px solid rgba(255,255,255,0.1); padding: 25px;
        margin-bottom: 20px; box-shadow: 0 8px 32px 0 rgba(0,0,0,0.2);
    }}

    .badge {{ padding: 6px 14px; border-radius: 50px; font-weight: 700; text-transform: uppercase; font-size: 0.8rem; }}
    .badge-spam {{ background: rgba(255,75,75,0.2); color: #ff4b4b; border: 1px solid #ff4b4b; }}
    .badge-ham {{ background: rgba(9,171,59,0.2); color: #09ab3b; border: 1px solid #09ab3b; }}

    .card {{
        border-radius: 18px;
        padding: 20px;
        background: rgba(255,255,255,0.05);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255,255,255,0.08);
        transition: all 0.3s ease;
    }}

    .empty-state {{
        text-align: center;
        opacity: 0.7;
    }}
    </style>
""", unsafe_allow_html=True)

# --- ML CORE ---
@st.cache_resource
def load_model():
    try:
        df = pd.read_csv("spam.csv", encoding='ISO-8859-1')[['v1', 'v2']]
        df.columns = ['label', 'text']
        df['label'] = df['label'].map({'ham': 0, 'spam': 1})
        X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.2, random_state=42)
        pipe = Pipeline([('v', CountVectorizer()), ('m', MultinomialNB())])
        pipe.fit(X_train, y_train)
        return pipe, accuracy_score(y_test, pipe.predict(X_test))
    except: return None, 0

pipeline, model_acc = load_model()

if 'history' not in st.session_state: st.session_state.history = []

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("## ⚙️ Security Console")
    st.markdown("---")
    
    # Theme Toggle
    if st.toggle("🌙 Dark Mode", value=(st.session_state.theme == 'dark')):
        if st.session_state.theme != 'dark': st.session_state.theme = 'dark'; st.rerun()
    else:
        if st.session_state.theme != 'light': st.session_state.theme = 'light'; st.rerun()

    st.markdown("### 📊 Session Stats")
    s_c = sum(1 for x in st.session_state.history if x['result'] == 'Spam')
    h_c = sum(1 for x in st.session_state.history if x['result'] == 'Not Spam')
    sc1, sc2 = st.columns(2)
    sc1.metric("Spam", s_c)
    sc2.metric("Safe", h_c)

    if st.button("Clear Analytics", use_container_width=True):
        st.session_state.history = []; st.rerun()

# --- HEADER ---
logo_html = f'<img src="data:image/png;base64,{logo_base64}" class="logo-img">' if logo_base64 else f'<div class="logo-img" style="display:flex;align-items:center;justify-content:center;background:white;">{svg_fallback}</div>'
st.markdown(f'<div class="header-container"><h1 class="main-title">Spam Email Classifier</h1>{logo_html}</div>', unsafe_allow_html=True)

# --- ANALYSIS SECTION ---
st.markdown('<div class="glass-card">', unsafe_allow_html=True)
st.markdown("###  Security Scan")
u_input = st.text_area("Paste content to scan:", height=120, placeholder="Example: Get a free gift card now...")
if st.button(" Run Analysis"):
    if u_input:
        with st.spinner("Analyzing..."):
            time.sleep(0.5)
            p = pipeline.predict([u_input])[0]
            pb = pipeline.predict_proba([u_input])[0]
            res = "Spam" if p == 1 else "Not Spam"
            cf = round(pb[1 if p==1 else 0] * 100, 1)
            st.session_state.history.insert(0, {'text': u_input, 'result': res, 'confidence': cf})
            st.rerun()
    else:
        st.warning("Please enter some text first.")
st.markdown('</div>', unsafe_allow_html=True)

# --- RESULT + ANALYTICS (with empty state) ---
if "history" not in st.session_state or len(st.session_state.history) == 0:
    st.markdown("""
    <div class="card empty-state" style="padding: 60px 30px;">
        <h3>No Data Yet </h3>
        <p>Run analysis to see results and analytics here.</p>
    </div>
    """, unsafe_allow_html=True)
else:
    # --- RESULT SECTION ---
    latest = st.session_state.history[0]
    is_s = latest['result'] == "Spam"
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Classification Result")
        st.markdown(f"<div class='badge {'badge-spam' if is_s else 'badge-ham'}'>{latest['result']}</div>", unsafe_allow_html=True)
        st.markdown(f"**AI Confidence Score:** {latest['confidence']}%")
        st.progress(latest['confidence']/100)
        if is_s:
            st.error("🚨 HIGH RISK: Spam detected.")
        else:
            st.success("✅ SECURE: No threat found.")

    with col2:
        st.markdown("### 🛡️ Threat Meter")
        fig_g = go.Figure(go.Indicator(
            mode="gauge+number",
            value=latest['confidence'] if is_s else (100 - latest['confidence']),
            gauge={
                'axis': {'range': [0, 100], 'tickcolor': "gray"},
                'bar': {'color': "#ff4b4b" if is_s else "#09ab3b"},
                'steps': [{'range': [0, 50], 'color': 'rgba(0, 255, 0, 0.1)'}, 
                          {'range': [50, 100], 'color': 'rgba(255, 0, 0, 0.1)'}]
            }
        ))
        fig_g.update_layout(height=280, margin=dict(l=20, r=20, t=10, b=10), paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_g, use_container_width=True)

    # --- ANALYTICS SECTION ---
    st.markdown("---")
    st.markdown("## 📊 Session Analytics")
    c1, c2 = st.columns(2)
    
    with c1:
        st.markdown("#### Spam vs Safe Ratio")
        df_h = pd.DataFrame(st.session_state.history)
        fig_pie = px.pie(df_h, names='result', hole=0.6, color='result',
                         color_discrete_map={'Spam': '#ff4b4b', 'Not Spam': '#09ab3b'})
        fig_pie.update_layout(paper_bgcolor='rgba(0,0,0,0)', showlegend=True, height=300, 
                              margin=dict(l=0, r=0, t=30, b=0), legend=dict(font=dict(color="#888")))
        st.plotly_chart(fig_pie, use_container_width=True)
        
    with c2:
        st.markdown("#### Confidence Trend")
        if len(st.session_state.history) > 1:
            df_line = pd.DataFrame(st.session_state.history[::-1])
            fig_line = px.line(df_line, y='confidence', markers=True)
            fig_line.update_layout(
                xaxis_title="Scan Sequence", 
                yaxis_title="Confidence (%)",
                paper_bgcolor='rgba(0,0,0,0)', 
                plot_bgcolor='rgba(0,0,0,0)', 
                height=300, 
                margin=dict(l=0, r=0, t=30, b=0),
                font=dict(color="#888")
            )
            st.plotly_chart(fig_line, use_container_width=True)
        else:
            st.info("Additional scans required for trend line.")

# FOOTER
st.markdown(f"""
    <div style="text-align: center; padding: 40px 0; opacity: 0.6; font-size: 0.9rem;">
        Built with by Sagar Tadiyal<br>
        <small>Model Accuracy: {model_acc*100:.2f}% |</small>
    </div>
""", unsafe_allow_html=True)
