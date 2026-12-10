import io
import time
import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageDraw
from diffusers import DDPMPipeline

MODEL_ID = "google/ddpm-cifar10-32"
DEVICE = "cpu"  # Streamlit Community Cloud ve yerel CPU için güvenli varsayılan

st.set_page_config(
    page_title="DDPM Image Studio",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
:root { color-scheme: dark; }
.stApp { background: radial-gradient(ellipse at 80% 0%, #182747 0%, #0b1120 42%, #080d18 100%); }
section[data-testid="stSidebar"] { background: #0d1628; border-right: 1px solid #263650; }
header[data-testid="stHeader"] { background: transparent !important; pointer-events: none; }
header[data-testid="stHeader"] [data-testid="stExpandSidebarButton"] { pointer-events: auto; }
[data-testid="stToolbar"], [data-testid="stDecoration"] { display: none !important; }
.block-container { padding-top: 2.75rem; max-width: 1250px; }
.hero { padding: 2rem 0 1rem 0; }
.eyebrow { color:#67dff5; letter-spacing:2px; font-size:.75rem; font-weight:800; }
.hero h1 { font-size: clamp(2.5rem, 5vw, 4.5rem); line-height:1.05; font-weight:850; }
.gradient { background:linear-gradient(90deg,#67dff5,#a78bfa);-webkit-background-clip:text;background-clip:text;color:transparent; }
.subtle { color:#a8b6cc; font-size:1.05rem; max-width:780px; }
.panel { background:linear-gradient(145deg,#17243a,#101a2b); border:1px solid #2b3c58; border-radius:18px; padding:1.2rem; }
.kicker { color:#67dff5; font-size:.75rem; letter-spacing:1.8px; font-weight:800; }
div[data-testid="stMetric"] { background:#111d30; padding:12px 15px; border:1px solid #2b3c58; border-radius:12px; }
.stButton>button[kind="primary"] { background:#67dff5; color:#07121d; border:0; font-weight:800; }
hr { border-color:#2b3c58; }
.small-note { color:#93a4bd; font-size:.85rem; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="DDPM modeli indiriliyor ve belleğe yükleniyor…")
def load_pipeline():
    pipe = DDPMPipeline.from_pretrained(MODEL_ID)
    pipe = pipe.to(DEVICE)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def tensor_to_pil(tensor):
    """BCHW tensorunu [-1, 1] aralığından PIL RGB görüntüsüne çevirir."""
    x = tensor.detach().float().cpu().clamp(-1, 1)
    x = ((x[0].permute(1, 2, 0).numpy() + 1.0) * 127.5).round().astype(np.uint8)
    return Image.fromarray(x, mode="RGB")


def uploaded_to_tensor(image):
    image = image.convert("RGB").resize((32, 32), Image.Resampling.LANCZOS)
    array = np.asarray(image).astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


def pil_to_tensor(image):
    return uploaded_to_tensor(image)


@st.cache_data
def get_preset_images(size=128):
    """İleri süreç denemeleri için harici dosya gerektirmeyen hazır görseller üretir."""
    presets = {}

    # 1. Renkli Gradyan
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / max(size - 1, 1)
    r = (xx * 255).astype(np.uint8)
    g = (yy * 255).astype(np.uint8)
    b = (((1.0 - xx) * 0.6 + yy * 0.4) * 255).astype(np.uint8)
    grad_rgb = np.stack([r, g, b], axis=-1)
    presets["Renkli Gradyan"] = Image.fromarray(grad_rgb, mode="RGB")

    # 2. Geometrik Şekiller
    shapes = Image.new("RGB", (size, size), (18, 26, 44))
    draw = ImageDraw.Draw(shapes)
    pad = max(size // 10, 8)
    draw.ellipse([pad, pad, size // 2 - 4, size // 2 - 4], fill=(103, 223, 245))
    draw.rectangle([size // 2 + 6, pad, size - pad, size // 2 - 4], fill=(167, 139, 250))
    draw.polygon(
        [(size // 2, size // 2 + 8), (pad, size - pad), (size - pad, size - pad)],
        fill=(251, 191, 36),
    )
    presets["Geometrik Şekiller"] = shapes

    # 3. Satranç Tahtası
    cells = 8
    cell_px = max(size // cells, 1)
    board = np.zeros((size, size, 3), dtype=np.uint8)
    for row in range(cells):
        for col in range(cells):
            y0, y1 = row * cell_px, min((row + 1) * cell_px, size)
            x0, x1 = col * cell_px, min((col + 1) * cell_px, size)
            if (row + col) % 2 == 0:
                board[y0:y1, x0:x1] = [236, 242, 248]
            else:
                board[y0:y1, x0:x1] = [30, 41, 59]
    presets["Satranç Tahtası"] = Image.fromarray(board, mode="RGB")

    # 4. Eşmerkezli Halkalar
    target = Image.new("RGB", (size, size), (15, 23, 42))
    t_draw = ImageDraw.Draw(target)
    cx, cy = size // 2, size // 2
    ring_colors = [(239, 68, 68), (248, 250, 252), (56, 189, 248), (167, 139, 250)]
    for idx, color in enumerate(ring_colors):
        radius = int((size * 0.44) * (1.0 - idx * 0.22))
        if radius > 2:
            t_draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=color)
    presets["Eşmerkezli Halkalar"] = target

    return presets


def run_sampling(pipe, steps=50, seed=42, keep_steps=False):
    """DDPM geri sürecini açık döngüyle çalıştırır; ara örnekleri seçerek saklar."""
    scheduler = pipe.scheduler
    scheduler.set_timesteps(steps)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    sample_size = pipe.unet.config.sample_size
    if isinstance(sample_size, (tuple, list)):
        height, width = sample_size
    else:
        height = width = sample_size
    channels = pipe.unet.config.in_channels
    sample = torch.randn((1, channels, height, width), generator=generator, device="cpu")
    snapshots = []
    total = len(scheduler.timesteps)
    capture_indices = set(np.linspace(0, total - 1, min(8, total), dtype=int).tolist()) if keep_steps else set()
    progress = st.progress(0, text="Başlangıç gürültüsü hazırlanıyor…")
    for index, timestep in enumerate(scheduler.timesteps):
        with torch.inference_mode():
            model_output = pipe.unet(sample, timestep).sample
            step_output = scheduler.step(model_output, timestep, sample, generator=generator)
            sample = step_output.prev_sample
            pred_x0 = step_output.pred_original_sample
        if index in capture_indices:
            snapshots.append({
                "step": index + 1,
                "sample": tensor_to_pil(sample),
                "pred_x0": tensor_to_pil(pred_x0),
            })
        progress.progress((index + 1) / total, text=f"Geri süreç adımı: {index + 1}/{total}")
    progress.empty()
    return tensor_to_pil(sample), snapshots


def add_forward_noise(pipe, image, timestep, seed=123):
    scheduler = pipe.scheduler
    x0 = pil_to_tensor(image)
    t = min(int(timestep), scheduler.config.num_train_timesteps - 1)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    noise = torch.randn(x0.shape, generator=generator)
    t_tensor = torch.tensor([t], dtype=torch.long)
    with torch.inference_mode():
        xt = scheduler.add_noise(x0, noise, t_tensor)
    alpha_bar = float(scheduler.alphas_cumprod[t].item())
    return tensor_to_pil(xt), alpha_bar, t


def image_download(image, filename):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    st.download_button(
        "⬇ Görüntüyü indir",
        data=buffer.getvalue(),
        file_name=filename,
        mime="image/png",
    )


# Kenar çubuğu navigasyonu
st.sidebar.markdown("## ◈ DDPM Image Studio")
st.sidebar.caption("Denoising Diffusion Probabilistic Models")
page = st.sidebar.radio(
    "Bölümler",
    ["Genel Bakış", "Görüntü Üretimi", "İleri Süreç", "Geri Süreç", "Teorik Bilgiler"],
)
st.sidebar.divider()
st.sidebar.markdown("**Kullanılan model**")
st.sidebar.code("google/ddpm-cifar10-32")
st.sidebar.caption("32 × 32 piksel • CIFAR-10")

if page == "Genel Bakış":
    st.markdown(
        '<div class="hero"><div class="eyebrow">DENOISING DIFFUSION PROBABILISTIC MODELS</div>'
        '<h1>Gürültüden <span class="gradient">görüntüye.</span></h1>'
        '<p class="subtle">DDPM’nin ileri süreç ve geri süreç adımlarını keşfet. Gerçek bir difüzyon modeliyle '
        'yeni görüntüler oluştur ve modelin gürültüyü nasıl öğrendiğini incele.</p></div>',
        unsafe_allow_html=True,
    )
    st.info("Bu uygulama, önceden eğitilmiş gerçek bir DDPM modelini kullanır. İlk model yüklemesi internet hızına bağlı olarak birkaç dakika sürebilir.")
    a, b, c = st.columns(3)
    a.metric("Model", "DDPM")
    b.metric("Çıktı boyutu", "32 × 32")
    c.metric("Örnek veri kümesi", "CIFAR-10")
    st.markdown("### Difüzyonun iki yönü")
    left, right = st.columns(2)
    with left:
        st.markdown(
            '<div class="panel"><div class="kicker">01 / İLERİ SÜREÇ</div>'
            '<h3>İleri süreç (Forward Diffusion)</h3>'
            '<p>Gerçek görüntüye kademeli olarak Gauss gürültüsü eklenir. Zaman adımı arttıkça görüntüdeki '
            'bilgi azalır ve örnek saf gürültüye yaklaşır.</p>'
            '<code>q(xₜ | xₜ₋₁) = N(√αₜ xₜ₋₁, βₜI)</code></div>',
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            '<div class="panel"><div class="kicker">02 / GERİ SÜREÇ</div>'
            '<h3>Geri süreç (Reverse Diffusion)</h3>'
            '<p>Sinir ağı, gürültülü örnekteki gürültüyü tahmin eder. Bu tahmin her adımda kullanılarak '
            'gürültüden anlamlı bir görüntü örneği üretilir.</p>'
            '<code>pθ(xₜ₋₁ | xₜ)</code></div>',
            unsafe_allow_html=True,
        )
    st.markdown("### Uygulamada neler yapabilirsin?")
    st.write("- **Görüntü üretimi:** Rastgele gürültüden yeni CIFAR-10 örneği üret.")
    st.write("- **İleri süreç:** Hazır görsellerden seç veya kendi görselini yükle; seçtiğin zaman adımında gürültü ekle.")
    st.write("- **Geri süreç:** Gerçek modelin ara örnekleme adımlarını görüntüle.")
    st.caption("Not: Kullanılan hazır model 32×32 çözünürlüklü CIFAR-10 görüntüleri üretmek üzere eğitilmiştir; yüksek çözünürlüklü fotoğraf üreticisi değildir.")

elif page == "Görüntü Üretimi":
    st.markdown('<div class="kicker">02 / GERÇEK MODEL ÇIKARIMI</div>', unsafe_allow_html=True)
    st.title("Görüntü üretimi")
    st.write("Model, rastgele bir gürültü tensöründen başlayarak öğrenilmiş geri süreç adımlarını uygular.")
    with st.form("generate_form"):
        col1, col2 = st.columns(2)
        with col1:
            steps = st.slider("Örnekleme adımı", 10, 100, 50, 5)
        with col2:
            seed = st.number_input("Rastgelelik tohumu (seed)", 0, 999999, 42)
        submitted = st.form_submit_button("✦ Görüntü oluştur", type="primary", use_container_width=True)
    if submitted:
        try:
            pipe = load_pipeline()
            start = time.time()
            with st.spinner("DDPM örnek oluşturuyor…"):
                generated, _ = run_sampling(pipe, steps=steps, seed=seed, keep_steps=False)
            st.success(f"Görüntü üretildi. Süre: {time.time() - start:.1f} saniye")
            st.image(
                generated.resize((256, 256), Image.Resampling.NEAREST),
                caption="DDPM çıktısı — 32×32 piksel (ekranda büyütülmüş)",
                width=320,
            )
            image_download(generated, "ddpm-generated.png")
        except Exception as exc:
            st.error(f"Model çalıştırılamadı: {exc}")
    st.caption("İlk çalıştırmada model Hugging Face üzerinden indirilir. CPU üzerinde üretim, seçilen adım sayısına bağlı olarak zaman alabilir.")

elif page == "İleri Süreç":
    st.markdown('<div class="kicker">03 / İLERİ SÜREÇ</div>', unsafe_allow_html=True)
    st.title("İleri süreç")
    st.write("Hazır görsellerden birini seç veya kendi görselini yükle; DDPM eğitim zaman çizelgesindeki gürültü programını kullanarak Gauss gürültüsü ekle.")

    presets = get_preset_images(size=128)
    source_mode = st.radio(
        "Görsel kaynağı",
        ["Hazır görsel seç", "Kendi görselini yükle"],
        horizontal=True,
    )

    selected_image = None
    source_label = ""

    if source_mode == "Hazır görsel seç":
        preset_name = st.selectbox("Hazır görseller", list(presets.keys()))
        selected_image = presets[preset_name]
        source_label = preset_name
        st.image(selected_image, caption=f"Seçilen hazır görsel: {preset_name}", width=180)
    else:
        uploaded = st.file_uploader("Bir görüntü yükle", type=["png", "jpg", "jpeg", "webp"])
        if uploaded is not None:
            selected_image = Image.open(uploaded).convert("RGB")
            source_label = "Yüklenen görsel"
        else:
            st.info("Kendi görselinle denemek için yukarıdan bir dosya yükle veya 'Hazır görsel seç' seçeneğini kullan.")

    timestep = st.slider("Zaman adımı (t)", 0, 999, 250)
    seed = st.number_input("Gürültü tohumu", 0, 999999, 123, key="forward_seed")

    if selected_image is not None:
        st.caption("Girdi görseli işlem sırasında 32×32 boyutuna yeniden ölçeklendirilir.")
        if st.button("Gürültü ekle", type="primary"):
            try:
                pipe = load_pipeline()
                noisy, alpha_bar, actual_t = add_forward_noise(pipe, selected_image, timestep, seed)
                c1, c2 = st.columns(2)
                with c1:
                    st.image(selected_image, caption=f"Orijinal görüntü ({source_label})", use_container_width=True)
                with c2:
                    st.image(
                        noisy.resize((256, 256), Image.Resampling.NEAREST),
                        caption=f"Gürültülü xₜ — t={actual_t}",
                        width=256,
                    )
                st.metric("α̅ₜ (alpha bar)", f"{alpha_bar:.6f}")
                st.latex(r"x_t = \sqrt{\bar{\alpha}_t}x_0 + \sqrt{1-\bar{\alpha}_t}\epsilon")
                image_download(noisy, f"ileri-surec-t{actual_t}.png")
            except Exception as exc:
                st.error(f"İleri süreç uygulanamadı: {exc}")

elif page == "Geri Süreç":
    st.markdown('<div class="kicker">04 / GERİ SÜREÇ</div>', unsafe_allow_html=True)
    st.title("Geri süreç")
    st.write("Gerçek DDPM modelinin gürültü tahmin ederek görüntü oluşturma sürecinden seçilmiş ara kareleri incele.")
    with st.form("reverse_form"):
        col1, col2 = st.columns(2)
        with col1:
            steps = st.slider("Geri süreç adımı", 10, 100, 40, 5, key="reverse_steps")
        with col2:
            seed = st.number_input("Rastgelelik tohumu", 0, 999999, 7, key="reverse_seed")
        submitted = st.form_submit_button("Geri süreci başlat", type="primary", use_container_width=True)
    if submitted:
        try:
            pipe = load_pipeline()
            start = time.time()
            with st.spinner("Ara adımlar hesaplanıyor…"):
                final_image, snapshots = run_sampling(pipe, steps=steps, seed=seed, keep_steps=True)
            st.success(f"Geri süreç tamamlandı. Süre: {time.time() - start:.1f} saniye")
            st.subheader("Ara adımlar")
            tab_pred, tab_noisy = st.tabs([
                "Tahmin edilen gerçek görüntü (x̂₀)",
                "Gürültülü ara örnek (xₜ)",
            ])
            with tab_pred:
                st.caption("Modelin her adımda gürültünün altından tahmin ettiği temiz/gerçek görüntü (pred_original_sample).")
                cols_pred = st.columns(4)
                for index, snap in enumerate(snapshots):
                    with cols_pred[index % 4]:
                        st.image(
                            snap["pred_x0"].resize((160, 160), Image.Resampling.NEAREST),
                            caption=f"Adım {snap['step']}/{steps}",
                            use_container_width=True,
                        )
            with tab_noisy:
                st.caption("Difüzyonun o adımdaki gerçek gürültülü ara durumu (prev_sample).")
                cols_noisy = st.columns(4)
                for index, snap in enumerate(snapshots):
                    with cols_noisy[index % 4]:
                        st.image(
                            snap["sample"].resize((160, 160), Image.Resampling.NEAREST),
                            caption=f"Adım {snap['step']}/{steps}",
                            use_container_width=True,
                        )
            st.subheader("Sonuç")
            st.image(
                final_image.resize((256, 256), Image.Resampling.NEAREST),
                caption="Nihai DDPM örneği",
                width=320,
            )
            image_download(final_image, "geri-surec-sonuc.png")
        except Exception as exc:
            st.error(f"Geri süreç çalıştırılamadı: {exc}")

elif page == "Teorik Bilgiler":
    st.markdown('<div class="kicker">05 / TEORİK ALTYAPI</div>', unsafe_allow_html=True)
    st.title("DDPM teorik bilgileri")
    with st.expander("1. Gauss Gürültüsü (Gaussian Noise)", expanded=True):
        st.write("Gauss gürültüsü, normal dağılımdan örneklenen rastgele değerlerdir. DDPM ileri süreçte bu gürültüyü görüntüye kontrollü biçimde ekler.")
        st.latex(r"\epsilon \sim \mathcal{N}(0,I)")
    with st.expander("2. İleri Süreç"):
        st.write("Her adımda önceki örneğe az miktarda gürültü eklenir. βₜ gürültü varyansını, αₜ = 1 − βₜ değerini ve α̅ₜ ise α değerlerinin kümülatif çarpımını ifade eder.")
        st.latex(r"q(x_t|x_{t-1})=\mathcal{N}(x_t;\sqrt{\alpha_t}x_{t-1},\beta_t I)")
        st.latex(r"q(x_t|x_0)=\mathcal{N}(x_t;\sqrt{\bar{\alpha}_t}x_0,(1-\bar{\alpha}_t)I)")
    with st.expander("3. Gürültü Tahmini (Noise Prediction)"):
        st.write("Model, xₜ örneğine eklenmiş gürültüyü tahmin etmeyi öğrenir. Eğitimde yaygın amaç, gerçek gürültü ile tahmin edilen gürültü arasındaki kare hata farkını azaltmaktır.")
        st.latex(r"\mathcal{L}_{simple}=\mathbb{E}_{x_0,\epsilon,t}[\|\epsilon-\epsilon_\theta(x_t,t)\|^2]")
    with st.expander("4. U-Net'in Rolü"):
        st.write("DDPM'de kullanılan gürültü tahmin ağı çoğunlukla U-Net mimarisindedir. Kodlayıcı-kod çözücü yapısı ve atlama bağlantıları sayesinde farklı uzamsal ölçeklerdeki bilgiyi işler.")
    with st.expander("5. Geri Süreç"):
        st.write("Geri süreç, xₜ örneğinden bir önceki daha az gürültülü örneği tahmin eder. Bu uygulama, Diffusers kütüphanesindeki DDPMScheduler ve önceden eğitilmiş U-Net ağı ile örnekleme yapar.")
        st.latex(r"p_\theta(x_{t-1}|x_t)")
    st.warning("Bu uygulama önceden eğitilmiş modeli kullanır; modelin eğitimini gerçekleştirmez. Gösterilen çıktı ve ara kareler gerçek model çıkarımından alınır.")

st.sidebar.divider()
st.sidebar.caption("Üniversite ders sunumu için hazırlanmış demonstrasyon.")

