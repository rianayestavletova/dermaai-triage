import os
import cv2
import numpy as np
from PIL import Image
import streamlit as st
from fpdf import FPDF

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import timm

st.set_page_config(page_title="DermaAI Triage", page_icon="🔬", layout="centered")

TEXTS = {
    "Русский": {
        "title": "🔬 DermaAI — Триаж кожных образований",
        "subtitle": "Предварительная оценка риска и подготовка отчёта для врача. Не является медицинским диагнозом.",
        "weights_ok": "✅ Загружены веса `{name}`.",
        "weights_no": "⚠️ Файл весов `{name}` не найден в репозитории.",
        "sec1": "1. Фото участка кожи и эталон 1×1 см",
        "sec1_desc": "Положите рядом с областью проверки белый лист бумаги с чёрным квадратом **10×10 мм (1×1 см)** при ровном освещении.",
        "mode": "Способ загрузки:",
        "mode_file": "Загрузить файл",
        "mode_cam": "Снять на камеру",
        "upload": "Выберите фото (JPG, PNG)",
        "cam": "Сделайте снимок",
        "duck_exp": "Дополнительно: «Симптом гадкого утёнка»",
        "duck_up": "Загрузите фото обычной, спокойной родинки (опционально)",
        "sec2": "2. Клинический мини-тест и фототип кожи",
        "age": "Возраст (лет)",
        "itch": "Есть зуд или жжение",
        "grew": "Замечен рост образования",
        "hurt": "Есть боль при нажатии",
        "changed": "Изменилась форма или цвет",
        "bleed": "Была кровоточивость или мокнутие",
        "fitz": "Фототип кожи по шкале Фитцпатрика:",
        "dull": "Удалять волоски фильтром DullRazor",
        "wb": "Выравнивать баланс белого",
        "btn": "Запустить анализ",
        "err_no_img": "Сначала загрузите фото или сделайте снимок.",
        "warn_blur": "Снимок слегка размыт. Рекомендуется переснять более чётко.",
        "err_skin": "На кадре обнаружено слишком мало пикселей кожи. Убедитесь, что участок кожи хорошо виден.",
        "cap_proc": "Подготовленное фото",
        "cap_meas": "Эталон 10 мм и замер",
        "size_ok": "Измеренный диаметр по эталону 10 мм: **{mm} мм**.",
        "size_no": "Чёрный квадрат 10×10 мм не распознан — размер в мм не вычислен.",
        "cap_cam": "Карта внимания модели (Grad-CAM)",
        "sec3": "3. Уровень приоритета (Триаж)",
        "idx": "Интегральный индекс триажа",
        "high": "🔴 **Высокий приоритет:** рекомендуется обратиться к дерматологу или дерматоонкологу для очного осмотра и дерматоскопии.",
        "mid": "🟡 **Средний приоритет:** рекомендуется плановая консультация дерматолога и контроль изменений в динамике.",
        "low": "🟢 **Низкий приоритет:** выраженных тревожных признаков по введённым данным не выявлено. Соблюдайте защиту от УФ-излучения.",
        "pdf_btn": "📄 Скачать PDF-паспорт для врача",
    },
    "Қазақша": {
        "title": "🔬 DermaAI — Тері түзілімдерін триаждау",
        "subtitle": "Дәрігерге арналған алдын ала қауіпті бағалау және есеп. Медициналық диагноз емес.",
        "weights_ok": "✅ `{name}` салмақтары жүктелді.",
        "weights_no": "⚠️ Репозиторийден `{name}` салмақ файлы табылмады.",
        "sec1": "1. Тері суреті және 1×1 см эталоны",
        "sec1_desc": "Тексеру аймағының жанына **10×10 мм (1×1 см)** қара шаршысы бар ақ қағазды қойып, жарық жерде түсіріңіз.",
        "mode": "Жүктеу тәсілі:",
        "mode_file": "Файлды жүктеу",
        "mode_cam": "Камераға түсіру",
        "upload": "Суретті таңдаңыз (JPG, PNG)",
        "cam": "Суретке түсіріңіз",
        "duck_exp": "Қосымша: «Ұсқынсыз үйрек симптомы»",
        "duck_up": "Қалыпты, мазаламайтын меңіңіздің суретін жүктеңіз (міндетті емес)",
        "sec2": "2. Клиникалық мини-тест және тері фототипі",
        "age": "Жасыңыз",
        "itch": "Қышу немесе ашу бар",
        "grew": "Түзілімнің өсуі байқалды",
        "hurt": "Басқанда ауырсыну бар",
        "changed": "Пішіні немесе түсі өзгерді",
        "bleed": "Қанау немесе сулану болды",
        "fitz": "Фитцпатрик шкаласы бойынша тері фототипі:",
        "dull": "DullRazor сүзгісімен түктерді тазалау",
        "wb": "Ақ түс теңгерімін түзету",
        "btn": "Талдауды бастау",
        "err_no_img": "Алдымен суретті жүктеңіз немесе түсіріңіз.",
        "warn_blur": "Сурет сәл бұлыңғыр. Анығырақ қайта түсіру ұсынылады.",
        "err_skin": "Кадрда тері пиксельдері тым аз. Тері бөлігі анық көрінуі керек.",
        "cap_proc": "Өңделген сурет",
        "cap_meas": "10 мм эталон және өлшем",
        "size_ok": "10 мм эталон бойынша өлшенген диаметр: **{mm} мм**.",
        "size_no": "10×10 мм қара шаршы танылмады — мм өлшемі есептелмеді.",
        "cap_cam": "Модельдің назар картасы (Grad-CAM)",
        "sec3": "3. Басымдық деңгейі (Триаж)",
        "idx": "Интегралды триаж индексі",
        "high": "🔴 **Жоғары басымдық:** жақын арада дерматолог немесе дерматоонкологқа қаралып, дерматоскопия жасау ұсынылады.",
        "mid": "🟡 **Орташа басымдық:** дерматологтың жоспарлы кеңесі және өзгерістерді бақылау ұсынылады.",
        "low": "🟢 **Төмен басымдық:** енгізілген деректер бойынша айқын қауіпті белгілер анықталмады. Күннен қорғаныңыз.",
        "pdf_btn": "📄 Дәрігерге арналған PDF-төлқұжатты жүктеу",
    },
    "English": {
        "title": "🔬 DermaAI — Skin Lesion Triage",
        "subtitle": "Pre-visit risk triage and clinical summary generator. Not a medical diagnosis.",
        "weights_ok": "✅ Loaded model weights `{name}`.",
        "weights_no": "⚠️ Weights file `{name}` not found in repository.",
        "sec1": "1. Lesion Photo & 1×1 cm Reference Marker",
        "sec1_desc": "Place a white sheet with a **10×10 mm (1×1 cm)** black square next to the skin area under even lighting.",
        "mode": "Input method:",
        "mode_file": "Upload image",
        "mode_cam": "Use camera",
        "upload": "Choose an image (JPG, PNG)",
        "cam": "Take a photo",
        "duck_exp": "Optional: 'Ugly Duckling' Sign",
        "duck_up": "Upload a photo of a normal mole (optional)",
        "sec2": "2. Clinical Mini-Questionnaire & Skin Phototype",
        "age": "Age (years)",
        "itch": "Itching or burning",
        "grew": "Noticeable growth",
        "hurt": "Pain or tenderness",
        "changed": "Change in shape or color",
        "bleed": "Bleeding or oozing",
        "fitz": "Fitzpatrick Skin Phototype:",
        "dull": "Remove hair artifacts (DullRazor)",
        "wb": "Normalize white balance",
        "btn": "Run Triage Analysis",
        "err_no_img": "Please upload or capture an image first.",
        "warn_blur": "The image looks slightly blurry. Retaking a sharper photo is recommended.",
        "err_skin": "Too few skin pixels detected. Ensure the skin area is clearly visible.",
        "cap_proc": "Pre-processed Image",
        "cap_meas": "10 mm Reference & Measurement",
        "size_ok": "Measured diameter via 10 mm reference: **{mm} mm**.",
        "size_no": "10×10 mm black square not detected — size in mm not calculated.",
        "cap_cam": "Model Attention Heatmap (Grad-CAM)",
        "sec3": "3. Triage Priority Level",
        "idx": "Composite Triage Index",
        "high": "🔴 **High Priority:** Prompt in-person evaluation and dermoscopy by a dermatologist is recommended.",
        "mid": "🟡 **Moderate Priority:** Routine dermatologist visit and follow-up monitoring are recommended.",
        "low": "🟢 **Low Priority:** No prominent warning signs detected from inputs. Maintain UV protection.",
        "pdf_btn": "📄 Download Clinical PDF Summary",
    },
}

lang = st.selectbox("Language / Тіл / Язык", ["Русский", "Қазақша", "English"])
T = TEXTS[lang]


class SkinMultimodalNet(nn.Module):
    def __init__(self, num_clinical=6):
        super().__init__()
        self.backbone = timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)
        vis_dim = self.backbone.num_features
        self.clinical_branch = nn.Sequential(
            nn.Linear(num_clinical, 32),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 32),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(vis_dim + 32, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.35),
            nn.Linear(128, 1),
        )

    def forward(self, image, clinical):
        vis_feat = self.backbone(image)
        clin_feat = self.clinical_branch(clinical)
        return self.head(torch.cat([vis_feat, clin_feat], dim=1)).squeeze(1)

    def extract_visual_embedding(self, image):
        return F.normalize(self.backbone(image), p=2, dim=1)


@st.cache_resource
def load_model():
    net = SkinMultimodalNet(num_clinical=6)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = ("derma_multimodal_finetuned.pth", "derma_multimodal.pth")

    for filename in candidates:
        weights_path = os.path.join(base_dir, filename)
        if os.path.exists(weights_path):
            try:
                state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
            except TypeError:
                state_dict = torch.load(weights_path, map_location="cpu")
            net.load_state_dict(state_dict)
            net.eval()
            return net, True, filename

    net.eval()
    return net, False, candidates[0]


model, has_trained_weights, loaded_weights_name = load_model()

IMG_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def check_sharpness(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return score, score >= 45.0


def check_skin_presence(img_rgb):
    ycrcb = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb)
    _, cr, cb = cv2.split(ycrcb)
    skin_mask = (cr >= 133) & (cr <= 178) & (cb >= 77) & (cb <= 132)
    ratio = float(np.mean(skin_mask))
    return ratio, ratio >= 0.12


def calibrate_white_balance(img_rgb):
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_chan, a_chan, b_chan = cv2.split(lab)
    scale = l_chan / 255.0
    a_chan = np.clip(a_chan - (np.mean(a_chan) - 128.0) * scale * 0.8, 0, 255)
    b_chan = np.clip(b_chan - (np.mean(b_chan) - 128.0) * scale * 0.8, 0, 255)
    return cv2.cvtColor(cv2.merge([l_chan, a_chan, b_chan]).astype(np.uint8), cv2.COLOR_LAB2RGB)


def remove_hair_dullrazor(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, hair_mask = cv2.threshold(blackhat, 16, 255, cv2.THRESH_BINARY)
    hair_mask = cv2.dilate(hair_mask, np.ones((2, 2), np.uint8), iterations=1)
    return cv2.inpaint(img_rgb, hair_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)


def detect_reference_and_measure_mm(img_rgb):
    annotated = img_rgb.copy()
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 85, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    px_per_mm = None
    ref_box = None
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(cnt) < 400:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(approx)
            if h > 0 and 0.75 <= (w / float(h)) <= 1.25:
                px_per_mm = ((w + h) / 2.0) / 10.0
                ref_box = (x, y, w, h)
                cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 200, 90), 3)
                cv2.putText(
                    annotated, "10mm Ref", (x, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 90), 2
                )
                break

    diameter_mm = None
    adapt = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 10
    )
    lesion_contours, _ = cv2.findContours(adapt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in sorted(lesion_contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(cnt) < 150:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if ref_box and abs(x - ref_box[0]) < 25 and abs(y - ref_box[1]) < 25:
            continue
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (235, 65, 65), 2)
        if px_per_mm and px_per_mm > 0:
            diameter_mm = round(max(w, h) / px_per_mm, 1)
            cv2.putText(
                annotated, f"{diameter_mm} mm", (x, min(annotated.shape[0] - 10, y + h + 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 65, 65), 2
            )
        break

    return annotated, diameter_mm, (px_per_mm is not None)


def generate_gradcam_overlay(net, img_tensor, clinical_tensor, orig_rgb):
    activations, gradients = [], []
    fh = net.backbone.conv_head.register_forward_hook(lambda m, i, o: activations.append(o))
    bh = net.backbone.conv_head.register_full_backward_hook(lambda m, gi, go: gradients.append(go[0]))

    net.zero_grad()
    net(img_tensor, clinical_tensor).backward()
    fh.remove()
    bh.remove()

    if not activations or not gradients:
        return orig_rgb

    act = activations[0].detach().squeeze(0)
    grad = gradients[0].detach().squeeze(0)
    weights = torch.mean(grad, dim=(1, 2))
    cam = sum(w * act[c] for c, w in enumerate(weights))
    cam = torch.relu(cam).numpy()
    if cam.max() > 0:
        cam = cam / cam.max()

    h, w, _ = orig_rgb.shape
    heatmap = cv2.applyColorMap(np.uint8(255 * cv2.resize(cam, (w, h))), cv2.COLORMAP_JET)
    return cv2.addWeighted(orig_rgb, 0.62, cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB), 0.38, 0)


def build_clinical_pdf(measured_rgb, gradcam_rgb, info_dict):
    Image.fromarray(measured_rgb).save("/tmp/measured.jpg")
    Image.fromarray(gradcam_rgb).save("/tmp/gradcam.jpg")
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "DermaAI - Pre-Visit Clinical Triage Summary", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(
        0, 6,
        "Disclaimer: Automated screening report for clinical reference only. Not a medical diagnosis."
    )
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, f"Triage Priority Score: {info_dict['score_pct']}% ({info_dict['priority_en']})", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Patient Age: {info_dict['age']} | Skin Phototype: {info_dict['fitz']}", ln=True)
    pdf.cell(0, 6, f"Measured Lesion Diameter (10mm ref): {info_dict['diameter']}", ln=True)
    pdf.cell(0, 6, f"Reported Symptoms: {info_dict['symptoms']}", ln=True)
    if info_dict["duck_sim"] is not None:
        pdf.cell(0, 6, f"Ugly Duckling Cosine Similarity: {info_dict['duck_sim']:.2f}", ln=True)
    pdf.ln(6)
    pdf.image("/tmp/measured.jpg", x=15, y=82, w=85)
    pdf.image("/tmp/gradcam.jpg", x=110, y=82, w=85)
    return bytes(pdf.output())


st.title(T["title"])
st.caption(T["subtitle"])
if has_trained_weights:
    st.success(T["weights_ok"].format(name=loaded_weights_name))
else:
    st.warning(T["weights_no"].format(name=loaded_weights_name))

st.subheader(T["sec1"])
st.write(T["sec1_desc"])
photo_mode = st.radio(T["mode"], [T["mode_file"], T["mode_cam"]], horizontal=True)
uploaded_file = (
    st.file_uploader(T["upload"], type=["jpg", "jpeg", "png"])
    if photo_mode == T["mode_file"]
    else st.camera_input(T["cam"])
)

with st.expander(T["duck_exp"]):
    ref_mole_file = st.file_uploader(T["duck_up"], type=["jpg", "jpeg", "png"], key="ref_mole")

st.subheader(T["sec2"])
col_a, col_b = st.columns(2)
with col_a:
    age = st.number_input(T["age"], min_value=1, max_value=110, value=25)
    itch = st.checkbox(T["itch"])
    grew = st.checkbox(T["grew"])
with col_b:
    hurt = st.checkbox(T["hurt"])
    changed = st.checkbox(T["changed"])
    bleed = st.checkbox(T["bleed"])

fitzpatrick = st.selectbox(T["fitz"], ["I-II (Light)", "III-IV (Olive / Medium / Asian)", "V-VI (Dark)"])
use_dullrazor = st.checkbox(T["dull"], value=True)
use_wb = st.checkbox(T["wb"], value=True)

if st.button(T["btn"], type="primary", use_container_width=True):
    if uploaded_file is None:
        st.error(T["err_no_img"])
        st.stop()

    raw_rgb = np.array(Image.open(uploaded_file).convert("RGB"))
    if not check_sharpness(raw_rgb)[1]:
        st.warning(T["warn_blur"])
    if not check_skin_presence(raw_rgb)[1]:
        st.error(T["err_skin"])
        st.stop()

    proc_rgb = calibrate_white_balance(raw_rgb) if use_wb else raw_rgb
    if use_dullrazor:
        proc_rgb = remove_hair_dullrazor(proc_rgb)

    measured_rgb, diameter_mm, found_square = detect_reference_and_measure_mm(proc_rgb)
    c1, c2 = st.columns(2)
    c1.image(proc_rgb, caption=T["cap_proc"], use_container_width=True)
    c2.image(measured_rgb, caption=T["cap_meas"], use_container_width=True)

    if found_square and diameter_mm is not None:
        st.info(T["size_ok"].format(mm=diameter_mm))
    else:
        st.caption(T["size_no"])

    cos_sim = None
    if ref_mole_file is not None:
        ref_pil = Image.open(ref_mole_file).convert("RGB")
        with torch.no_grad():
            emb_target = model.extract_visual_embedding(IMG_TRANSFORM(Image.fromarray(proc_rgb)).unsqueeze(0))
            emb_ref = model.extract_visual_embedding(IMG_TRANSFORM(ref_pil).unsqueeze(0))
            cos_sim = float(F.cosine_similarity(emb_target, emb_ref).item())
        st.caption(f"Ugly Duckling Cosine Similarity: {cos_sim:.2f}")

    img_tensor = IMG_TRANSFORM(Image.fromarray(proc_rgb)).unsqueeze(0)
    clin_tensor = torch.tensor(
        [[float(itch), float(grew), float(hurt), float(changed), float(bleed), float(age) / 100.0]],
        dtype=torch.float32,
    )

    with torch.no_grad():
        prob_model = float(torch.sigmoid(model(img_tensor, clin_tensor)).item())

    gradcam_rgb = generate_gradcam_overlay(model, img_tensor, clin_tensor, proc_rgb)
    st.image(gradcam_rgb, caption=T["cap_cam"], use_container_width=True)

    symptom_bonus = (0.06 if grew else 0.0) + (0.08 if bleed else 0.0) + (0.04 if changed else 0.0)
    size_bonus = 0.04 if (diameter_mm is not None and diameter_mm >= 6.0) else 0.0
    final_score = float(np.clip(prob_model + symptom_bonus + size_bonus, 0.01, 0.99))

    st.subheader(T["sec3"])
    st.progress(final_score, text=f"{T['idx']}: {final_score * 100:.0f}%")

    if final_score >= 0.62:
        st.error(T["high"])
        priority_en = "HIGH PRIORITY"
    elif final_score >= 0.35:
        st.warning(T["mid"])
        priority_en = "MODERATE PRIORITY"
    else:
        st.success(T["low"])
        priority_en = "LOW PRIORITY"

    active_symptoms = [
        n for n, f in [
            ("Itching", itch), ("Growth", grew), ("Pain", hurt), ("Color/Shape change", changed), ("Bleeding", bleed)
        ] if f
    ]
    pdf_bytes = build_clinical_pdf(
        measured_rgb,
        gradcam_rgb,
        {
            "score_pct": int(round(final_score * 100)),
            "priority_en": priority_en,
            "age": age,
            "fitz": fitzpatrick,
            "diameter": f"{diameter_mm} mm" if diameter_mm is not None else "Not calibrated",
            "symptoms": ", ".join(active_symptoms) if active_symptoms else "None reported",
            "duck_sim": cos_sim,
        },
    )
    st.download_button(
        label=T["pdf_btn"],
        data=pdf_bytes,
        file_name="DermaAI_Clinical_Summary.pdf",
        mime="application/pdf",
        use_container_width=True,
    )
