import streamlit as st
import pandas as pd
import os
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# 1. Sahifa sozlamalari
st.set_page_config(page_title="Lex.uz AI - Professional Tizim", page_icon="⚖️", layout="wide")

# --- MUKKAMMAL CSS DIZAYN ---
st.markdown("""
    <style>
    .main { background-color: #f4f7f9; }
    .stSidebar { background-color: #ffffff !important; border-right: 1px solid #e0e0e0; }
    .header-banner {
        background: linear-gradient(90deg, #003366 0%, #0056b3 100%);
        padding: 30px; color: white; text-align: center;
        border-radius: 15px; margin-bottom: 25px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    .stat-card {
        background: white; padding: 20px; border-radius: 12px;
        border-top: 5px solid #0056b3; text-align: center;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05); margin-bottom: 20px;
    }
    .legal-card {
        background: white; padding: 25px; border-radius: 15px;
        border-left: 10px solid #28a745; box-shadow: 0 10px 30px rgba(0,0,0,0.1);
    }
    .soha-box {
        background: white; padding: 10px; border-radius: 8px;
        border: 1px solid #d1d9e0; font-size: 14px; text-align: center;
        transition: 0.3s;
    }
    .soha-box:hover { transform: translateY(-3px); border-color: #0056b3; background: #f0f7ff; }
    </style>
    """, unsafe_allow_html=True)

# --- MODEL VA DATASETNI YUKLASH ---
@st.cache_resource
def load_lex_system():
    if os.path.exists('dataset.xlsx'):
        df = pd.read_excel('dataset.xlsx')
        X, y = df.iloc[:, 1].astype(str), df.iloc[:, 2].astype(str)
        model = Pipeline([('tfidf', TfidfVectorizer(ngram_range=(1, 3))), ('clf', MultinomialNB(alpha=0.01))])
        model.fit(X, y)
        return model, len(df)
    return None, 0

model, total_rows = load_lex_system()

# --- SIDEBAR ---
with st.sidebar:
    st.image("https://lex.uz/img/logo.png", width=180)
    st.markdown("### 📊 Tizim holati")
    st.markdown(f"""
        <div class="stat-card">
            <p style='color: #666; margin:0;'>Dataset hajmi</p>
            <h2 style='color: #003366; margin:0;'>{total_rows:,}</h2>
            <p style='font-size: 12px; color: #888;'>qator ma'lumot</p>
        </div>
    """, unsafe_allow_html=True)
    
    st.metric("Sohalar", "17 ta")
    st.metric("AI Versiya", "5.0 Ultra")
    st.divider()
    st.info("Ushbu tizim Adliya vazirligi ochiq ma'lumotlari asosida o'qitilgan.")

# --- ASOSIY EKRAN ---
st.markdown("""
    <div class="header-banner">
        <h1 style='margin:0;'>⚖️ LEX.UZ AI: INTELLEKTUAL TAHLIL PORTALI</h1>
        <p style='opacity: 0.9;'>Hujjatlarni avtomatik klassifikatsiya qilish va huquqiy yordam tizimi</p>
    </div>
""", unsafe_allow_html=True)

# Dataset namunalari olib tashlangani uchun ustunlar nisbatini o'zgartirdim (yoki ustunlarsiz ham qilish mumkin)
col_main, col_info = st.columns([7, 3])

with col_main:
    st.subheader("🔍 Huquqiy tahlil uchun matn kiriting")
    user_input = st.text_area("Matn", placeholder="Masalan: Tadbirkorlik subyektlariga soliq imtiyozlari berish tartibi...", height=250, label_visibility="collapsed")
    
    if st.button("🚀 AQLLI TAHLILNI BOSHLASH", use_container_width=True):
        if user_input:
            legal_keywords = ['qonun', 'kodeks', 'huquq', 'modda', 'band', 'qaror', 'farmon', 'nizom', 'tartib', 'soliq', 'sud', 'jinoyat', 'mehnat', 'shartnoma']
            is_legal = any(word in user_input.lower() for word in legal_keywords)
            
            if not is_legal:
                st.error("❌ Xatolik: Bu matn huquqiy hujjat emas! Tizim faqat qonunchilikka oid ma'lumotlarni qabul qiladi.")
            else:
                with st.spinner('Tahlil qilinmoqda...'):
                    time.sleep(1)
                    if model:
                        probs = model.predict_proba([user_input])
                        max_p = probs.max() * 100
                        pred = model.predict([user_input])[0]
                        
                        if max_p < 75:
                            st.warning(f"⚠️ Tizim ushbu matnni past ishonch ({max_p:.1f}%) bilan tahlil qildi.")
                        else:
                            st.balloons()
                            st.markdown(f"""
                                <div class="legal-card">
                                    <h2 style='color: #003366; margin:0;'>NATIJA: {pred.upper()}</h2>
                                    <p style='font-size: 18px; color: #28a745;'>Ishonch darajasi: <b>{max_p:.1f}%</b></p>
                                    <hr>
                                    <p><b>Lex.uz xulosasi:</b> Kiritilgan hujjat <b>{pred}</b> sohasiga oid.</p>
                                    <a href="https://lex.uz" target="_blank"><button style="background: #003366; color: white; border:none; padding:10px 20px; border-radius:5px; cursor:pointer;">Lex.uz dan batafsil ko'rish</button></a>
                                </div>
                            """, unsafe_allow_html=True)
        else:
            st.warning("Tahlil uchun matn kiriting!")

with col_info:
    st.markdown("""
        <div class="stat-card" style='border-top-color: #ffc107;'>
            <h4>Eng faol soha</h4>
            <p style='font-weight: bold; color: #0056b3;'>Fuqarolik huquqi</p>
        </div>
        <div style="background: #e9f0f7; padding: 15px; border-radius: 10px; font-size: 14px;">
            <b>Eslatma:</b> Tizim faqat O'zbekiston Respublikasi qonunchiligidagi 17 ta asosiy yo'nalish bo'yicha tahlil o'tkazadi.
        </div>
    """, unsafe_allow_html=True)

# --- SOHALAR GRIDI ---
st.write("---")
st.subheader("🏛️ Klassifikatsiya qilinadigan sohalar (17 ta)")
sohalar = ["Konstitutsiyaviy", "Ma’muriy", "Jinoyat", "Soliq", "Moliya", "Ekologiya", "Sog'liqni saqlash", "Fuqarolik", "Ijtimoiy ta’minot", "Ta'lim", "Mehnat", "Oila", "Qishloq xo'jaligi", "Raqamli", "Transport", "Energetika", "Tadbirkorlik"]

grid = st.columns(4)
for i, s in enumerate(sohalar):
    with grid[i % 4]:
        st.markdown(f'<div class="soha-box">🔹 {s} huquqi</div>', unsafe_allow_html=True)

st.markdown("<br><p style='text-align: center; color: #999;'>© 2026 Lex.uz AI Online System</p>", unsafe_allow_html=True)