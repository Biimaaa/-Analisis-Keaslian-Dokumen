import streamlit as st
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from io import BytesIO
import base64
import tempfile
import os

# Konfigurasi halaman Streamlit
st.set_page_config(
    page_title="Deteksi Manipulasi Dokumen",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Judul aplikasi
st.title("🔍 Deteksi Manipulasi Dokumen dengan Analisis Tekstur")
st.markdown("""
Aplikasi ini mendeteksi indikasi manipulasi pada dokumen (ijazah, sertifikat, dokumen resmi) 
menggunakan **analisis tekstur** dan metode **Level Sweep**.
""")

# Sidebar untuk informasi dan parameter
with st.sidebar:
    st.header("📋 Tentang Aplikasi")
    st.markdown("""
    **Metode Deteksi:**
    1. **Level Sweep**: Analisis variasi lokal brightness
    2. **Analisis Tekstur**: Deteksi inkonsistensi tekstur
    3. **Edge Detection**: Identifikasi perubahan tajam
    
    **Teknologi:** OpenCV, NumPy, PIL
    **Pendekatan:** Image Processing Klasik (non-ML)
    """)
    
    st.divider()
    
    st.header("⚙️ Parameter Proses")
    
    # Parameter preprocessing
    st.subheader("Preprocessing")
    resize_factor = st.slider("Faktor Resize", 0.3, 1.0, 0.7, 0.05)
    denoise_level = st.slider("Level Denoise", 1, 15, 5, 2)
    
    # Parameter level sweep
    st.subheader("Level Sweep")
    window_size = st.slider("Ukuran Window", 5, 51, 21, 2)
    sweep_threshold = st.slider("Threshold", 0.0, 1.0, 0.2, 0.05)
    
    # Parameter deteksi
    st.subheader("Deteksi")
    edge_threshold1 = st.slider("Edge Threshold 1", 1, 100, 30, 5)
    edge_threshold2 = st.slider("Edge Threshold 2", 1, 200, 90, 10)
    
    # Pilihan metode tambahan
    st.subheader("Metode Tambahan")
    use_sobel = st.checkbox("Gunakan Sobel Edge Detection", False)
    use_laplacian = st.checkbox("Gunakan Laplacian Variance", True)
    
    st.divider()
    
    st.info("ℹ️ Area berwarna merah menunjukkan potensi manipulasi")

# Fungsi untuk konversi PDF ke image (placeholder)
def pdf_to_image(pdf_file):
    # Untuk implementasi nyata, gunakan pdf2image atau PyMuPDF
    st.info("Konversi PDF ke image (implementasi aktual memerlukan pdf2image)")
    return None

# Fungsi preprocessing
def preprocess_image(image, resize_factor=0.7, denoise_level=5):
    """Preprocess gambar: resize, konversi ke grayscale, dan denoise"""
    # Resize gambar
    height, width = image.shape[:2]
    new_width = int(width * resize_factor)
    new_height = int(height * resize_factor)
    resized = cv2.resize(image, (new_width, new_height))
    
    # Konversi ke grayscale jika perlu
    if len(resized.shape) == 3:
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    else:
        gray = resized
    
    # Normalisasi
    normalized = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    
    # Denoise dengan Gaussian Blur
    denoised = cv2.GaussianBlur(normalized, (denoise_level, denoise_level), 0)
    
    return resized, gray, denoised

# Fungsi Level Sweep
def level_sweep_analysis(image, window_size=21, threshold=0.2):
    """Analisis variasi brightness lokal menggunakan Level Sweep"""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Normalisasi
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    
    # Hitung mean lokal dengan filter box
    local_mean = cv2.boxFilter(gray, cv2.CV_32F, (window_size, window_size))
    
    # Hitung variasi lokal
    squared_diff = (gray.astype(np.float32) - local_mean) ** 2
    local_variance = cv2.boxFilter(squared_diff, cv2.CV_32F, (window_size, window_size))
    
    # Normalisasi variance
    local_variance_norm = cv2.normalize(local_variance, None, 0, 1, cv2.NORM_MINMAX)
    
    # Threshold untuk deteksi area mencurigakan
    suspicious_mask = (local_variance_norm > threshold).astype(np.uint8) * 255
    
    # Morfologi untuk membersihkan mask
    kernel = np.ones((5, 5), np.uint8)
    suspicious_mask = cv2.morphologyEx(suspicious_mask, cv2.MORPH_CLOSE, kernel)
    suspicious_mask = cv2.morphologyEx(suspicious_mask, cv2.MORPH_OPEN, kernel)
    
    return suspicious_mask, local_variance_norm

# Fungsi analisis tekstur tambahan
def texture_analysis(image, use_sobel=False, use_laplacian=True, threshold1=30, threshold2=90):
    """Analisis tekstur menggunakan edge detection"""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    results = {}
    
    # Canny Edge Detection
    edges_canny = cv2.Canny(gray, threshold1, threshold2)
    results['canny'] = edges_canny
    
    # Sobel Edge Detection (opsional)
    if use_sobel:
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        sobel_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        sobel_magnitude = cv2.normalize(sobel_magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        results['sobel'] = sobel_magnitude
    
    # Laplacian Variance (opsional)
    if use_laplacian:
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        laplacian_var = np.var(laplacian)
        laplacian_norm = cv2.normalize(np.abs(laplacian), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        results['laplacian'] = laplacian_norm
        results['laplacian_var'] = laplacian_var
    
    # Kombinasi deteksi edge
    combined_edges = cv2.bitwise_or(edges_canny, 
                                   results.get('sobel', np.zeros_like(edges_canny)) if use_sobel else edges_canny)
    
    # Threshold untuk area mencurigakan
    texture_mask = (combined_edges > 50).astype(np.uint8) * 255
    
    return texture_mask, results

# Fungsi untuk menggabungkan hasil deteksi
def combine_detection_masks(level_sweep_mask, texture_mask):
    """Gabungkan mask dari berbagai metode deteksi"""
    # Gabungkan mask
    combined_mask = cv2.bitwise_or(level_sweep_mask, texture_mask)
    
    # Temukan kontur
    contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter kontur kecil
    min_contour_area = 100
    filtered_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_contour_area]
    
    # Buat mask baru dengan kontur yang difilter
    filtered_mask = np.zeros_like(combined_mask)
    cv2.drawContours(filtered_mask, filtered_contours, -1, 255, -1)
    
    # Hitung persentase area mencurigakan
    total_pixels = combined_mask.shape[0] * combined_mask.shape[1]
    suspicious_pixels = np.sum(filtered_mask > 0)
    suspicious_percentage = (suspicious_pixels / total_pixels) * 100
    
    return filtered_mask, filtered_contours, suspicious_percentage

# Fungsi untuk membuat overlay
def create_overlay(original_image, mask, contours):
    """Buat overlay warna pada area yang terdeteksi"""
    # Buat salinan gambar asli
    overlay = original_image.copy()
    
    # Jika gambar grayscale, konversi ke BGR
    if len(overlay.shape) == 2:
        overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)
    
    # Buat mask merah semi-transparan
    red_mask = np.zeros_like(overlay)
    red_mask[mask > 0] = [0, 0, 255]  # Warna merah
    
    # Gabungkan dengan original
    alpha = 0.3  # Transparansi
    overlay = cv2.addWeighted(overlay, 1, red_mask, alpha, 0)
    
    # Gambar kontur
    cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)
    
    return overlay

# Fungsi untuk menampilkan histogram
def plot_histogram(image, title):
    """Buat histogram untuk analisis"""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(gray.ravel(), bins=256, range=[0, 256], alpha=0.7, color='blue')
    ax.set_title(title)
    ax.set_xlabel('Intensitas Pixel')
    ax.set_ylabel('Frekuensi')
    ax.grid(True, alpha=0.3)
    
    return fig

# Fungsi untuk download gambar
def get_image_download_link(img, filename, text):
    """Generate link untuk download gambar"""
    buffered = BytesIO()
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    img_pil.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    href = f'<a href="data:file/png;base64,{img_str}" download="{filename}">{text}</a>'
    return href

# Upload gambar
st.header("📤 Upload Dokumen")
uploaded_file = st.file_uploader(
    "Pilih dokumen (JPG, PNG, atau PDF)", 
    type=['jpg', 'jpeg', 'png', 'pdf']
)

if uploaded_file is not None:
    # Proses file yang diupload
    file_ext = uploaded_file.name.split('.')[-1].lower()
    
    if file_ext == 'pdf':
        # Konversi PDF ke image (dalam implementasi nyata, gunakan pdf2image)
        st.warning("Konversi PDF memerlukan library tambahan. Implementasi aktual menggunakan pdf2image.")
        # Untuk demo, anggap sebagai image
        image = Image.open(uploaded_file)
        image_np = np.array(image.convert('RGB'))
        image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    else:
        # Baca file image
        image = Image.open(uploaded_file)
        image_np = np.array(image.convert('RGB'))
        image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    
    # Tampilkan preview gambar asli
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📷 Gambar Asli")
        st.image(image, caption=f"Dimensi: {image_np.shape[1]}x{image_np.shape[0]}", use_column_width=True)
    
    # Proses deteksi manipulasi
    with st.spinner("🔄 Memproses gambar..."):
        # Preprocessing
        resized, gray, denoised = preprocess_image(
            image_np, 
            resize_factor=resize_factor, 
            denoise_level=denoise_level
        )
        
        # Level Sweep Analysis
        level_sweep_mask, variance_map = level_sweep_analysis(
            resized, 
            window_size=window_size, 
            threshold=sweep_threshold
        )
        
        # Texture Analysis
        texture_mask, texture_results = texture_analysis(
            denoised,
            use_sobel=use_sobel,
            use_laplacian=use_laplacian,
            threshold1=edge_threshold1,
            threshold2=edge_threshold2
        )
        
        # Combine detections
        final_mask, contours, suspicious_percentage = combine_detection_masks(
            level_sweep_mask, 
            texture_mask
        )
        
        # Create overlay
        overlay = create_overlay(resized, final_mask, contours)
        
        # Konversi overlay ke format PIL untuk ditampilkan
        overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        overlay_pil = Image.fromarray(overlay_rgb)
        
        # Tampilkan hasil
        with col2:
            st.subheader("🔍 Hasil Deteksi")
            st.image(overlay_pil, caption=f"Area mencurigakan: {suspicious_percentage:.2f}%", use_column_width=True)
        
        # Tampilkan metrics
        st.subheader("📊 Metrik Deteksi")
        col_metrics1, col_metrics2, col_metrics3 = st.columns(3)
        
        with col_metrics1:
            st.metric("Persentase Area Mencurigakan", f"{suspicious_percentage:.2f}%")
        
        with col_metrics2:
            if suspicious_percentage < 5:
                st.metric("Status Dokumen", "Normal", delta="Rendah")
            elif suspicious_percentage < 15:
                st.metric("Status Dokumen", "Perlu Diperiksa", delta="Sedang", delta_color="off")
            else:
                st.metric("Status Dokumen", "Mencurigakan", delta="Tinggi", delta_color="inverse")
        
        with col_metrics3:
            st.metric("Jumlah Area Terdeteksi", len(contours))
        
        # Tab untuk visualisasi detail
        st.subheader("📈 Visualisasi Detail")
        
        tab1, tab2, tab3, tab4 = st.tabs(["Preprocessing", "Level Sweep", "Edge Detection", "Histogram"])
        
        with tab1:
            col_pre1, col_pre2, col_pre3 = st.columns(3)
            with col_pre1:
                st.image(gray, caption="Grayscale", use_column_width=True)
            with col_pre2:
                st.image(denoised, caption="Denoised", use_column_width=True)
            with col_pre3:
                st.image(cv2.Canny(denoised, 50, 150), caption="Edges Awal", use_column_width=True)
        
        with tab2:
            col_ls1, col_ls2 = st.columns(2)
            with col_ls1:
                # Normalize variance map untuk display
                variance_display = cv2.normalize(variance_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                st.image(variance_display, caption="Level Sweep Variance Map", use_column_width=True)
            with col_ls2:
                st.image(level_sweep_mask, caption="Level Sweep Mask", use_column_width=True)
        
        with tab3:
            col_ed1, col_ed2 = st.columns(2)
            with col_ed1:
                st.image(texture_results.get('canny', texture_mask), 
                        caption="Canny Edge Detection", use_column_width=True)
            with col_ed2:
                if use_sobel:
                    st.image(texture_results.get('sobel', texture_mask), 
                            caption="Sobel Edge Detection", use_column_width=True)
                elif use_laplacian:
                    st.image(texture_results.get('laplacian', texture_mask), 
                            caption="Laplacian", use_column_width=True)
        
        with tab4:
            col_h1, col_h2 = st.columns(2)
            with col_h1:
                fig1 = plot_histogram(gray, "Histogram Gambar Asli")
                st.pyplot(fig1)
            with col_h2:
                fig2 = plot_histogram(denoised, "Histogram Setelah Preprocessing")
                st.pyplot(fig2)
        
        # Download hasil
        st.subheader("💾 Download Hasil")
        
        # Konversi ke format yang bisa didownload
        result_col1, result_col2, result_col3 = st.columns(3)
        
        with result_col1:
            # Original
            original_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            st.download_button(
                label="📥 Download Gambar Asli",
                data=cv2.imencode('.png', resized)[1].tobytes(),
                file_name="original.png",
                mime="image/png"
            )
        
        with result_col2:
            # Overlay
            overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
            st.download_button(
                label="📥 Download Hasil Deteksi",
                data=cv2.imencode('.png', overlay_bgr)[1].tobytes(),
                file_name="detection_result.png",
                mime="image/png"
            )
        
        with result_col3:
            # Mask saja
            mask_colored = cv2.cvtColor(final_mask, cv2.COLOR_GRAY2BGR)
            st.download_button(
                label="📥 Download Mask Area",
                data=cv2.imencode('.png', mask_colored)[1].tobytes(),
                file_name="detection_mask.png",
                mime="image/png"
            )
        
        # Penjelasan hasil
        st.subheader("📝 Interpretasi Hasil")
        
        if suspicious_percentage < 2:
            st.success("✅ **Dokumen tampak normal.** Area yang terdeteksi mencurigakan sangat sedikit.")
        elif suspicious_percentage < 10:
            st.warning("⚠️ **Perlu pemeriksaan lebih lanjut.** Terdapat beberapa area dengan tekstur tidak konsisten.")
        else:
            st.error("🚨 **Potensi manipulasi terdeteksi.** Terdapat banyak area dengan tekstur tidak konsisten yang mengindikasikan kemungkinan editing.")
        
        st.info("""
        **Penjelasan:**
        - **Area merah**: Area dengan variasi tekstur/brightness yang tidak konsisten
        - **Garis hijau**: Kontur area yang terdeteksi
        - **Histogram**: Distribusi intensitas pixel untuk analisis konsistensi
        
        **Catatan:** Hasil ini berdasarkan analisis tekstur dan tidak 100% akurat. 
        Dokumen asli mungkin memiliki variasi tekstur alami.
        """)

else:
    # Tampilkan contoh dan instruksi
    st.info("""
    **Instruksi Penggunaan:**
    1. Upload dokumen (ijazah, sertifikat, atau dokumen resmi) menggunakan uploader di atas
    2. Atur parameter deteksi di sidebar sesuai kebutuhan
    3. Sistem akan menganalisis dan menampilkan area potensial manipulasi
    4. Download hasil deteksi untuk dokumentasi
    
    **Contoh dokumen yang bisa dideteksi:**
    - Ijazah atau transkrip nilai
    - Sertifikat keahlian
    - Surat keterangan kerja
    - Dokumen legal lainnya
    """)
    
    # Tampilkan contoh deteksi
    st.subheader("🎯 Contoh Deteksi")
    
    col_ex1, col_ex2 = st.columns(2)
    
    with col_ex1:
        st.markdown("**Sebelum:** Dokumen Asli")
        st.image("https://via.placeholder.com/600x400/4A90E2/FFFFFF?text=Dokumen+Asli", 
                use_column_width=True)
    
    with col_ex2:
        st.markdown("**Sesudah:** Area Terdeteksi (Contoh)")
        st.image("https://via.placeholder.com/600x400/E74C3C/FFFFFF?text=Area+Manipulasi+Terdeteksi", 
                use_column_width=True)

# Footer
st.divider()
st.markdown("""
---
**Aplikasi Deteksi Manipulasi Dokumen**  
Dibangun dengan Streamlit, OpenCV, dan NumPy  
Metode: Level Sweep + Analisis Tekstur Klasik  
© 2024 - Sistem Deteksi Dokumen
""")