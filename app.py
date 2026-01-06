import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# --- 1. KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Pengolahan Citra Berwarna",
    page_icon="🎨",
    layout="wide"
)

# CSS Kustom (Tema RGB Modern)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;500;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
        color: #0d47a1;
    }
    .stApp {
        background: linear-gradient(180deg, #E3F2FD 0%, #FFFFFF 100%);
    }
    
    /* Styling Card Umum (Putih Bersih) */
    .css-1r6slb0, .stTabs, div[data-testid="stExpander"] {
        background-color: white;
        border-radius: 15px;
        padding: 20px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);
        border: 1px solid #e3f2fd;
    }

    /* --- KHUSUS CARD JUDUL (RGB STYLE) --- */
    .title-card {
        /* Gradient RGB: Merah -> Hijau -> Biru */
        background: linear-gradient(90deg, #FF5252 0%, #66BB6A 50%, #448AFF 100%);
        border-radius: 20px;
        padding: 40px 20px;
        text-align: center;
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.2);
        margin-bottom: 30px;
        color: white;
    }
    
    /* Memastikan Teks di dalam Card Judul berwarna Putih */
    .title-card h1 {
        color: white !important;
        font-weight: 800;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }
    .title-card p {
        color: #f1f8e9 !important;
        font-weight: 500;
        font-size: 1.2rem;
    }

    /* Heading Lain tetap Biru */
    h2, h3 { color: #1565C0; font-weight: 700; }
    
    /* Widget Metric */
    div[data-testid="stMetric"] {
        background-color: #F1F8E9;
        padding: 15px;
        border-radius: 12px;
        border-left: 5px solid #66BB6A; /* Aksen Hijau */
        box-shadow: 0 2px 5px rgba(0,0,0,0.05);
    }
    
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# --- 2. FUNGSI PEMROSESAN CITRA ---

def apply_kernel_blur(img_array, kernel_size):
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.GaussianBlur(img_array, (kernel_size, kernel_size), 0)

def process_rgb(image_array):
    # [cite_start]Latihan 1 [cite: 176-178]
    return image_array[:, :, 0], image_array[:, :, 1], image_array[:, :, 2]

def process_hsv(image_array):
    # [cite_start]Latihan 2 [cite: 194-197]
    hsv_img = cv2.cvtColor(image_array, cv2.COLOR_RGB2HSV)
    return hsv_img[:, :, 0], hsv_img[:, :, 1], hsv_img[:, :, 2]

def process_ntsc(image_array):
    # [cite_start]Latihan 3 [cite: 212-218]
    img = np.array(image_array, dtype=float)
    trans_matrix = np.array([
        [0.299, 0.587, 0.114], 
        [0.596, -0.274, -0.322], 
        [0.211, -0.523, 0.312]
    ])
    im_yiq = np.dot(img, trans_matrix.T)
    Y = np.uint8(np.clip(im_yiq[:, :, 0], 0, 255))
    I = np.uint8(np.clip(im_yiq[:, :, 1], 0, 255))
    Q = np.uint8(np.clip(im_yiq[:, :, 2], 0, 255))
    return Y, I, Q

def create_modern_histogram(data, color_hex, title):
    fig, ax = plt.subplots(figsize=(5, 2.5))
    ax.hist(data.ravel(), bins=256, range=(0, 256), color=color_hex, alpha=0.85)
    ax.set_title(title, fontsize=10, fontweight='bold', color='#1565C0')
    ax.axis('off')
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    plt.tight_layout()
    return fig

# --- 3. UI UTAMA (JUDUL CARD RGB) ---

st.markdown("""
<div class="title-card">
    <h1>🎨 Pengolahan Citra Berwarna</h1>
    <p>Analisis Dekomposisi RGB, HSV, NTSC & Kernel Filtering</p>
</div>
""", unsafe_allow_html=True)

# Layout Upload
col_spacer1, col_upload, col_spacer2 = st.columns([1, 2, 1])
with col_upload:
    with st.container():
        st.markdown("### 📤 Upload Gambar")
        uploaded_file = st.file_uploader("", type=["jpg", "png", "bmp", "tif"])

# --- 4. LOGIKA UTAMA ---

if uploaded_file is not None:
    # Load Image & Convert to RGB
    image_pil = Image.open(uploaded_file).convert('RGB')
    original_array = np.array(image_pil)
    
    # --- SIDEBAR ---
    with st.sidebar:
        st.markdown("### 🎛️ Pengaturan Kernel")
        st.info("Mengatur tingkat penghalusan (smoothing) citra.")
        
        # SLIDER Kernel (Default 5x5)
        kernel_size = st.slider(
            "Ukuran Kernel (Ganjil)", 
            min_value=1, max_value=31, value=5, step=2,
            help="Semakin besar nilai, semakin blur gambarnya."
        )
        
        st.markdown("---")
        if kernel_size > 1:
            st.warning(f"Status: Blur Aktif ({kernel_size}x{kernel_size})")
        else:
            st.success("Status: Citra Original")

    # TERAPKAN KERNEL
    if kernel_size > 1:
        processed_array = apply_kernel_blur(original_array, kernel_size)
    else:
        processed_array = original_array

    # --- TABS NAVIGASI ---
    tab_dashboard, tab_rgb, tab_hsv, tab_ntsc = st.tabs([
        "🏠 Dashboard", 
        "🔴 RGB Analysis", 
        "🎨 HSV Analysis", 
        "📺 NTSC Analysis"
    ])
    
    # --- TAB 1: DASHBOARD ---
    with tab_dashboard:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Citra Asli")
            st.image(original_array, use_container_width=True)
        with col2:
            st.markdown(f"#### Hasil Filter (Kernel {kernel_size})")
            st.image(processed_array, use_container_width=True)

    # --- TAB 2: RGB ---
    with tab_rgb:
        st.header("Analisis RGB")
        R, G, B = process_rgb(processed_array)
        
        c1, c2, c3 = st.columns(3)
        with c1:
            st.image(R, caption="Red Channel", use_container_width=True)
            st.metric("Avg Red", f"{np.mean(R):.1f}")
        with c2:
            st.image(G, caption="Green Channel", use_container_width=True)
            st.metric("Avg Green", f"{np.mean(G):.1f}")
        with c3:
            st.image(B, caption="Blue Channel", use_container_width=True)
            st.metric("Avg Blue", f"{np.mean(B):.1f}")

    # --- TAB 3: HSV ---
    with tab_hsv:
        st.header("Analisis HSV")
        H, S, V = process_hsv(processed_array)
        
        c1, c2, c3 = st.columns(3)
        with c1: st.image(H, caption="Hue", use_container_width=True)
        with c2: st.image(S, caption="Saturation", use_container_width=True)
        with c3: st.image(V, caption="Value", use_container_width=True)

    # --- TAB 4: NTSC ---
    with tab_ntsc:
        st.header("Analisis NTSC (YIQ)")
        Y, I, Q = process_ntsc(processed_array)
        
        show_hist = st.toggle("Tampilkan Histogram", value=True)
        
        c1, c2, c3 = st.columns(3)
        with c1:
            st.image(Y, caption="Y (Luminance)", use_container_width=True)
            if show_hist: st.pyplot(create_modern_histogram(Y, '#424242', 'Histogram Y'))
        with c2:
            st.image(I, caption="I (In-phase)", use_container_width=True)
            if show_hist: st.pyplot(create_modern_histogram(I, '#FB8C00', 'Histogram I'))
        with c3:
            st.image(Q, caption="Q (Quadrature)", use_container_width=True)
            if show_hist: st.pyplot(create_modern_histogram(Q, '#8E24AA', 'Histogram Q'))

else:
    st.markdown("""
    <div style='text-align: center; padding: 40px; background: rgba(255,255,255,0.6); border-radius: 20px; box-shadow: 0 4px 15px rgba(33, 150, 243, 0.1); border: 1px solid #e3f2fd;'>
        <h3 style='color: #1565C0;'>Menunggu Gambar...</h3>
        <p>Silakan upload gambar untuk memulai.</p>
    </div>
    """, unsafe_allow_html=True)