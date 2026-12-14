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

# =========================================================
# 1. ТЕКСТЫ ИНТЕРФЕЙСА И КЛАССЫ ЗАБОЛЕВАНИЙ (RU / KK / EN)
# =========================================================
TEXTS = {
    "Русский": {
        "title": "🔬 DermaAI — Триаж кожных образований",
        "subtitle": "Предварительная оценка риска и подготовка отчёта для врача. Не является медицинским диагнозом.",
        "weights_ok": "✅ Загружены веса `{name}` (пороги триажа: {low:.2f} / {high:.2f}).",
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
        "cap_meas": "Верифицированный эталон 10 мм и поиск очага",
        "cap_crop": "Выделенный кроп образования",
        "size_ok": "Измеренный диаметр по эталону 10 мм: **{mm} мм**.",
        "size_no": "Чёрный квадрат 10×10 мм не распознан — размер в мм не вычислен.",
        "lesion_fallback": "⚠️ Чёткий контрастный очаг не выделился автоматически — проанализирована центральная область кожи. Для точности снимите ближе при ровном свете.",
        "cap_cam": "Карта внимания модели (Grad-CAM++)",
        "focus_ok": "🎯 Точность фокуса Grad-CAM++ на очаге: **{pct}%**.",
        "focus_low": "⚠️ Внимание модели частично смещено от центра очага ({pct}%) — рекомендуется переснять ближе при ровном освещении.",
        "sec3": "3. Уровень приоритета (Триаж) и паттерны модели",
        "idx": "Вероятность онкологического риска (триаж-индекс)",
        "high": "🔴 **Высокий приоритет:** рекомендуется обратиться к дерматологу или дерматоонкологу для очного осмотра и дерматоскопии.",
        "mid": "🟡 **Средний приоритет:** рекомендуется плановая консультация дерматолога и контроль изменений в динамике.",
        "low": "🟢 **Низкий приоритет:** выраженных тревожных признаков по введённым данным не выявлено. Соблюдайте защиту от УФ-излучения.",
        "patterns_title": "Распределение паттернов модели (справочно, не диагноз):",
        "pdf_btn": "📄 Скачать PDF-паспорт для врача",
    },
    "Қазақша": {
        "title": "🔬 DermaAI — Тері түзілімдерін триаждау",
        "subtitle": "Дәрігерге арналған алдын ала қауіпті бағалау және есеп. Медициналық диагноз емес.",
        "weights_ok": "✅ `{name}` салмақтары жүктелді (триаж шектері: {low:.2f} / {high:.2f}).",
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
        "cap_meas": "10 мм эталон және түзілімді іздеу",
        "cap_crop": "Түзілімнің кесілген аймағы",
        "size_ok": "10 мм эталон бойынша өлшенген диаметр: **{mm} мм**.",
        "size_no": "10×10 мм қара шаршы танылмады — мм өлшемі есептелмеді.",
        "lesion_fallback": "⚠️ Контрастты түзілім автоматты түрде анықталмады — терінің орталық аймағы талданды. Дәлдік үшін жақынырақ түсіріңіз.",
        "cap_cam": "Модельдің назар картасы (Grad-CAM++)",
        "focus_ok": "🎯 Grad-CAM++ фокусының дәлдігі: **{pct}%**.",
        "focus_low": "⚠️ Модель назары түзілім ортасынан сәл ауытқыған ({pct}%) — біркелкі жарықта жақынырақ қайта түсіру ұсынылады.",
        "sec3": "3. Басымдық деңгейі (Триаж) және модель паттерндері",
        "idx": "Онкологиялық қауіп ықтималдығы (триаж индексі)",
        "high": "🔴 **Жоғары басымдық:** жақын арада дерматолог немесе дерматоонкологқа қаралып, дерматоскопия жасау ұсынылады.",
        "mid": "🟡 **Орташа басымдық:** дерматологтың жоспарлы кеңесі және өзгерістерді бақылау ұсынылады.",
        "low": "🟢 **Төмен басымдық:** енгізілген деректер бойынша айқын қауіпті белгілер анықталмады. Күннен қорғаныңыз.",
        "patterns_title": "Модель паттерндерінің үлестірімі (анықтамалық, диагноз емес):",
        "pdf_btn": "📄 Дәрігерге арналған PDF-төлқұжатты жүктеу",
    },
    "English": {
        "title": "🔬 DermaAI — Skin Lesion Triage",
        "subtitle": "Pre-visit risk triage and clinical summary generator. Not a medical diagnosis.",
        "weights_ok": "✅ Loaded model weights `{name}` (calibrated thresholds: {low:.2f} / {high:.2f}).",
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
        "cap_meas": "Verified 10 mm Reference & Lesion Detection",
        "cap_crop": "Focused Lesion Crop",
        "size_ok": "Measured diameter via 10 mm reference: **{mm} mm**.",
        "size_no": "10×10 mm black square not detected — size in mm not calculated.",
        "lesion_fallback": "⚠️ No high-contrast lesion isolated automatically — analyzed central skin area. Retake a closer photo under even light for best accuracy.",
        "cap_cam": "Model Attention Heatmap (Grad-CAM++)",
        "focus_ok": "🎯 Grad-CAM++ lesion focus score: **{pct}%**.",
        "focus_low": "⚠️ Model focus partially drifted from the lesion center ({pct}%) — consider retaking a closer photo under even lighting.",
        "sec3": "3. Triage Priority Level & Pattern Breakdown",
        "idx": "Malignancy Risk Score (Triage Index)",
        "high": "🔴 **High Priority:** Prompt in-person evaluation and dermoscopy by a dermatologist is recommended.",
        "mid": "🟡 **Moderate Priority:** Routine dermatologist visit and follow-up monitoring are recommended.",
        "low": "🟢 **Low Priority:** No prominent warning signs detected from inputs. Maintain UV protection.",
        "patterns_title": "Model pattern probabilities (informational only, not a diagnosis):",
        "pdf_btn": "📄 Download Clinical PDF Summary",
    },
}

LANG_CODE_MAP = {"Русский": "ru", "Қазақша": "kk", "English": "en"}

CLASS_NAMES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
MALIGNANT_IDXS = [1, 2, 4]  # BCC, MEL, SCC

DISEASE_INFO = {
    "MEL": {
        "ru": "Меланома (злокачественное образование)",
        "kk": "Меланома (қатерлі түзіліс)",
        "en": "Melanoma (malignant)",
    },
    "BCC": {
        "ru": "Базальноклеточная карцинома (базалиома)",
        "kk": "Базальды жасушалы карцинома (базалиома)",
        "en": "Basal cell carcinoma (BCC)",
    },
    "SCC": {
        "ru": "Плоскоклеточная карцинома (SCC)",
        "kk": "Жалпақ жасушалы карцинома (SCC)",
        "en": "Squamous cell carcinoma (SCC)",
    },
    "ACK": {
        "ru": "Актинический кератоз (предраковое изменение)",
        "kk": "Актиникалық кератоз (ісік алды өзгеріс)",
        "en": "Actinic keratosis (precancerous)",
    },
    "NEV": {
        "ru": "Меланоцитарный невус (родинка)",
        "kk": "Меланоцитарлық невус (мең)",
        "en": "Melanocytic nevus (mole)",
    },
    "SEK": {
        "ru": "Себорейный кератоз (доброкачественное)",
        "kk": "Себореялық кератоз (қатерсіз)",
        "en": "Seborrheic keratosis (benign)",
    },
    "UNCERTAIN": {
        "ru": "Неопределённый / вне базовых классов (возможно, папиллома, бородавка, укус или редкое образование)",
        "kk": "Анықталмаған / базалық сыныптардан тыс (папиллома, сүйел, жәндік шағуы немесе сирек түзіліс болуы мүмкін)",
        "en": "Uncertain / out-of-distribution (possibly papilloma, wart, bite, or rare lesion)",
    },
}


def format_verified_diagnosis_report(
    probs: np.ndarray,
    lang_code: str = "ru",
    class_names: list[str] = CLASS_NAMES,
    conf_threshold: float = 0.50,
) -> tuple[str, str]:
    """Возвращает (локализованный отчёт, краткую строку на английском для PDF)."""
    locale = lang_code if lang_code in ("ru", "kk", "en") else "ru"
    paired = [(class_names[i], float(probs[i])) for i in range(min(len(probs), len(class_names)))]
    paired.sort(key=lambda x: x[1], reverse=True)
    top_key, top_p = paired[0]

    top3_local = ", ".join(
        f"{DISEASE_INFO.get(k, DISEASE_INFO['UNCERTAIN'])[locale]}: {p * 100:.1f}%"
        for k, p in paired[:3]
    )
    top3_en = ", ".join(f"{k}: {p * 100:.1f}%" for k, p in paired[:3])

    if top_p < conf_threshold:
        other_txt = DISEASE_INFO["UNCERTAIN"][locale]
        if locale == "kk":
            msg = f"Сенімділік төмен ({top_p * 100:.1f}%). {other_txt}. Топ-3: {top3_local}."
        elif locale == "en":
            msg = f"Low model confidence ({top_p * 100:.1f}%). {other_txt}. Top-3: {top3_local}."
        else:
            msg = f"Уверенность модели низкая ({top_p * 100:.1f}%). {other_txt}. Топ-3: {top3_local}."
        pdf_summary = f"Low confidence / OOD ({top_p * 100:.1f}%) | Top-3: {top3_en}"
    else:
        top_name = DISEASE_INFO.get(top_key, DISEASE_INFO["UNCERTAIN"])[locale]
        if locale == "kk":
            msg = f"Ең жақын паттерн: **{top_name}** ({top_p * 100:.1f}%). Топ-3: {top3_local}."
        elif locale == "en":
            msg = f"Closest pattern: **{top_name}** ({top_p * 100:.1f}%). Top-3: {top3_local}."
        else:
            msg = f"Наиболее близкий паттерн: **{top_name}** ({top_p * 100:.1f}%). Топ-3: {top3_local}."
        pdf_summary = f"{top_key} ({top_p * 100:.1f}%) | Top-3: {top3_en}"

    return msg, pdf_summary


# =========================================================
# 2. МУЛЬТИМОДАЛЬНАЯ НЕЙРОСЕТЬ (6 КЛАССОВ, СОВМЕСТИМА С V2)
# =========================================================
class SkinMultimodalNet(nn.Module):
    def __init__(self, num_clinical: int = 6, num_classes: int = 6):
        super().__init__()
        self.backbone = timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)
        vis_dim = self.backbone.num_features

        self.clinical_branch = nn.Sequential(
            nn.Linear(num_clinical, 32),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Dropout(0.2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(vis_dim + 32, 128),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, image, clinical):
        vis_feat = self.backbone(image)
        clin_feat = self.clinical_branch(clinical)
        return self.classifier(torch.cat([vis_feat, clin_feat], dim=1))

    def extract_visual_embedding(self, image):
        return F.normalize(self.backbone(image), p=2, dim=1)


@st.cache_resource
def load_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = (
        "derma_multimodal_v2_mednode.pth",
        "derma_multimodal_finetuned.pth",
        "derma_multimodal.pth",
    )

    for filename in candidates:
        weights_path = os.path.join(base_dir, filename)
        if not os.path.exists(weights_path):
            continue
        try:
            ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(weights_path, map_location="cpu")

        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
            class_names = list(ckpt.get("class_names", CLASS_NAMES))
            low_thr = float(ckpt.get("triage_low_threshold", 0.30))
            high_thr = float(ckpt.get("triage_high_threshold", 0.55))
        else:
            state_dict = ckpt
            class_names = list(CLASS_NAMES)
            low_thr, high_thr = 0.30, 0.55

        net = SkinMultimodalNet(num_clinical=6, num_classes=len(class_names))
        try:
            net.load_state_dict(state_dict)
            net.eval()
            return net, True, filename, class_names, low_thr, high_thr
        except RuntimeError:
            continue

    net = SkinMultimodalNet(num_clinical=6, num_classes=len(CLASS_NAMES))
    net.eval()
    return net, False, candidates[0], list(CLASS_NAMES), 0.30, 0.55


model, has_trained_weights, loaded_weights_name, active_class_names, low_thr, high_thr = load_model()

IMG_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# =========================================================
# 3. ПРЕДОБРАБОТКА, ДЕТЕКТОР ЭТАЛОНА 10 ММ И ПОИСК РОДИНКИ
# =========================================================
def check_sharpness(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return score, score >= 45.0


def check_skin_presence(img_rgb):
    ycrcb = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb)
    _, cr, cb = cv2.split(ycrcb)
    skin_mask = (cr >= 130) & (cr <= 182) & (cb >= 74) & (cb <= 135)
    ratio = float(np.mean(skin_mask))
    return ratio, ratio >= 0.10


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


def detect_reference_square_verified(img_rgb: np.ndarray) -> dict:
    """Находит чёрный квадрат 10x10 мм с тройной проверкой (геометрия + заливка + белое кольцо бумаги)."""
    h, w, _ = img_rgb.shape
    img_area = float(h * w)

    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    th_adapt = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 12
    )
    _, th_otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    th_comb = cv2.bitwise_and(th_adapt, th_otsu)

    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    th_comb = cv2.morphologyEx(th_comb, cv2.MORPH_CLOSE, k, iterations=2)
    th_comb = cv2.morphologyEx(th_comb, cv2.MORPH_OPEN, k, iterations=1)

    contours, _ = cv2.findContours(th_comb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_cand = None
    best_score = -1.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < img_area * 0.0015 or area > img_area * 0.16:
            continue

        peri = cv2.arcLength(cnt, True)
        if peri <= 0:
            continue
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        if not (4 <= len(approx) <= 6):
            continue

        rect = cv2.minAreaRect(cnt)
        (_, _), (rw, rh), _ = rect
        if rw < 15 or rh < 15:
            continue

        aspect = max(rw, rh) / max(1e-5, min(rw, rh))
        if aspect > 1.30:
            continue

        hull_area = cv2.contourArea(cv2.convexHull(cnt))
        solidity = area / max(1e-5, hull_area)
        rect_extent = area / max(1e-5, rw * rh)
        if solidity < 0.84 or rect_extent < 0.70:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        ix1, iy1 = x + max(2, bw // 6), y + max(2, bh // 6)
        ix2, iy2 = x + bw - max(2, bw // 6), y + bh - max(2, bh // 6)
        if ix2 <= ix1 or iy2 <= iy1:
            continue

        inner_mean = float(np.mean(gray[iy1:iy2, ix1:ix2]))
        if inner_mean > 95.0:
            continue

        pad = max(6, int(max(bw, bh) * 0.25))
        ox1, oy1 = max(0, x - pad), max(0, y - pad)
        ox2, oy2 = min(w, x + bw + pad), min(h, y + bh + pad)

        ring_mask = np.zeros((oy2 - oy1, ox2 - ox1), dtype=np.uint8)
        ring_mask[:, :] = 255
        ring_mask[y - oy1 : y + bh - oy1, x - ox1 : x + bw - ox1] = 0

        ring_pixels = gray[oy1:oy2, ox1:ox2][ring_mask > 0]
        if ring_pixels.size < 30:
            continue

        outer_mean = float(np.mean(ring_pixels))
        contrast = outer_mean - inner_mean
        if contrast < 45.0 or outer_mean < 110.0:
            continue

        side_px = (rw + rh) / 2.0
        px_per_mm = side_px / 10.0
        score = (solidity * 30.0) + (rect_extent * 25.0) + (contrast * 0.5) - (abs(aspect - 1.0) * 40.0)

        if score > best_score:
            best_score = score
            best_cand = {
                "found": True,
                "bbox": (x, y, x + bw, y + bh),
                "px_per_mm": float(px_per_mm),
            }

    return best_cand or {"found": False, "bbox": None, "px_per_mm": None}


def _get_clean_skin_mask(img_rgb: np.ndarray, ref_bbox=None) -> np.ndarray:
    """Строит маску кожи, исключая белый лист бумаги, эталон и силуэтные края руки."""
    h, w, _ = img_rgb.shape
    ycrcb = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb)
    _, cr, cb = cv2.split(ycrcb)
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    _, s, v = cv2.split(hsv)

    skin = (
        (cr >= 130) & (cr <= 182)
        & (cb >= 74) & (cb <= 135)
        & (s >= 18) & (s <= 205)
        & (v >= 35)
    ).astype(np.uint8) * 255

    paper_mask = ((s < 28) & (v > 145)).astype(np.uint8) * 255
    paper_mask = cv2.dilate(paper_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), iterations=2)
    skin = cv2.bitwise_and(skin, cv2.bitwise_not(paper_mask))

    if ref_bbox is not None:
        rx1, ry1, rx2, ry2 = ref_bbox
        pad = max(14, int(max(rx2 - rx1, ry2 - ry1) * 0.45))
        skin[max(0, ry1 - pad) : min(h, ry2 + pad), max(0, rx1 - pad) : min(w, rx2 + pad)] = 0

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, k_close, iterations=2)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(skin, connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = int(np.max(areas))
        clean = np.zeros_like(skin)
        for idx in range(1, num_labels):
            if stats[idx, cv2.CC_STAT_AREA] >= max_area * 0.25:
                clean[labels == idx] = 255
        skin = clean

    erode_px = max(7, int(min(h, w) * 0.02))
    eroded = cv2.erode(skin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px, erode_px)), iterations=1)
    return eroded if np.mean(eroded > 0) > 0.03 else skin


def detect_lesion_verified(
    img_rgb: np.ndarray,
    ref_bbox=None,
    px_per_mm: float | None = None,
    crop_scale: float = 3.2,
    min_crop_px: int = 160,
) -> dict:
    """Находит локальное кожное образование с кольцевой проверкой контраста DeltaE."""
    h, w, _ = img_rgb.shape
    img_area = float(h * w)
    skin_mask = _get_clean_skin_mask(img_rgb, ref_bbox=ref_bbox)

    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch, a_ch, b_ch = cv2.split(lab)

    saliency_total = np.zeros((h, w), dtype=np.float32)
    for frac in (0.04, 0.08):
        ks = max(13, int(min(h, w) * frac) | 1)
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
        bg_l = cv2.morphologyEx(l_ch, cv2.MORPH_CLOSE, ker)
        bg_a = cv2.morphologyEx(a_ch, cv2.MORPH_CLOSE, ker)
        bg_b = cv2.morphologyEx(b_ch, cv2.MORPH_CLOSE, ker)

        dark_delta = np.clip(bg_l - l_ch, 0.0, None)
        color_delta = np.sqrt((a_ch - bg_a) ** 2 + (b_ch - bg_b) ** 2)
        saliency_total += 0.65 * dark_delta + 0.35 * color_delta

    saliency_skin = np.where(skin_mask > 0, saliency_total, 0.0).astype(np.float32)
    saliency_skin = cv2.GaussianBlur(saliency_skin, (5, 5), 0)

    skin_vals = saliency_skin[skin_mask > 0]
    best_cand = None
    best_score = -1e9

    if skin_vals.size > 50 and float(np.max(skin_vals)) > 6.0:
        thr = max(float(np.percentile(skin_vals, 96.0)), float(np.mean(skin_vals) + 2.0 * np.std(skin_vals)))
        cand_mask = (saliency_skin >= thr).astype(np.uint8) * 255
        cand_mask = cv2.morphologyEx(cand_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        cand_mask = cv2.morphologyEx(cand_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=2)

        contours, _ = cv2.findContours(cand_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < max(20.0, img_area * 0.00008) or area > img_area * 0.08:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
            if aspect > 3.2:
                continue

            peri = cv2.arcLength(cnt, True)
            circularity = (4.0 * np.pi * area) / max(1e-5, peri * peri)
            solidity = area / max(1e-5, cv2.contourArea(cv2.convexHull(cnt)))
            if circularity < 0.25 or solidity < 0.62:
                continue

            equiv_diam_px = float(np.sqrt(4.0 * area / np.pi))
            diam_mm = (equiv_diam_px / px_per_mm) if (px_per_mm and px_per_mm > 0) else None
            if diam_mm is not None and (diam_mm < 1.0 or diam_mm > 35.0):
                continue

            pad = max(6, int(max(bw, bh) * 0.6))
            rx1, ry1 = max(0, x - pad), max(0, y - pad)
            rx2, ry2 = min(w, x + bw + pad), min(h, y + bh + pad)

            obj_mask = np.zeros((ry2 - ry1, rx2 - rx1), dtype=np.uint8)
            cv2.drawContours(obj_mask, [cnt - np.array([[[rx1, ry1]]])], -1, 255, thickness=-1)

            dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(7, pad), max(7, pad)))
            ring_mask = cv2.bitwise_and(cv2.dilate(obj_mask, dil_k) - obj_mask, skin_mask[ry1:ry2, rx1:rx2])
            if np.count_nonzero(ring_mask) < 25:
                continue

            sub_lab = lab[ry1:ry2, rx1:rx2]
            delta_e = float(np.linalg.norm(np.mean(sub_lab[obj_mask > 0], axis=0) - np.mean(sub_lab[ring_mask > 0], axis=0)))
            if delta_e < 8.5:
                continue

            score = (delta_e * 2.5) + (circularity * 22.0) + (solidity * 18.0)
            if score > best_score:
                best_score = score
                best_cand = {
                    "verified": True,
                    "lesion_box": (x, y, x + bw, y + bh),
                    "diameter_mm": round(diam_mm, 1) if diam_mm is not None else None,
                    "delta_e": round(delta_e, 1),
                }

    if best_cand is not None:
        lx1, ly1, lx2, ly2 = best_cand["lesion_box"]
        cx, cy = (lx1 + lx2) / 2.0, (ly1 + ly2) / 2.0
        obj_size = max(lx2 - lx1, ly2 - ly1)
        side = int(np.clip(obj_size * crop_scale, min_crop_px, min(h, w)))
    else:
        ys, xs = np.where(skin_mask > 0)
        cx, cy = (float(np.median(xs)), float(np.median(ys))) if len(xs) > 0 else (w / 2.0, h / 2.0)
        side = int(np.clip(min(h, w) * 0.50, min_crop_px, min(h, w)))
        best_cand = {
            "verified": False,
            "lesion_box": None,
            "diameter_mm": None,
            "delta_e": 0.0,
        }

    half = side // 2
    x1 = int(np.clip(cx - half, 0, max(0, w - side)))
    y1 = int(np.clip(cy - half, 0, max(0, h - side)))
    x2, y2 = min(w, x1 + side), min(h, y1 + side)

    best_cand["crop_rgb"] = img_rgb[y1:y2, x1:x2].copy()
    best_cand["crop_box"] = (x1, y1, x2, y2)
    return best_cand


# =========================================================
# 4. GRAD-CAM++ С ОЦЕНКОЙ ФОКУСА (БЕЗОПАСНЫЙ ХУК НА ТЕНЗОР)
# =========================================================
def _find_best_cam_layer(net: nn.Module) -> nn.Module:
    backbone = getattr(net, "backbone", net)
    if hasattr(backbone, "conv_head") and isinstance(backbone.conv_head, nn.Module):
        return backbone.conv_head
    convs = [m for m in backbone.modules() if isinstance(m, nn.Conv2d)]
    if not convs:
        raise RuntimeError("Conv2d layer for Grad-CAM++ not found.")
    return convs[-1]


def run_multimodal_gradcam_pp(
    net: nn.Module,
    crop_tensor: torch.Tensor,
    clinical_tensor: torch.Tensor,
    crop_rgb: np.ndarray,
    target_idx: int,
    lesion_box_in_full=None,
    crop_box=None,
    alpha: float = 0.48,
) -> tuple[np.ndarray, float | None]:
    """Строит Grad-CAM++ для SkinMultimodalNet и вычисляет долю фокуса на родинке."""
    net.eval()
    acts, grads = [], []
    layer = _find_best_cam_layer(net)

    def _fwd_hook(_m, _i, output):
        acts.append(output)
        if output.requires_grad:
            output.register_hook(lambda g: grads.append(g))

    h_fwd = layer.register_forward_hook(_fwd_hook)
    try:
        x_img = crop_tensor.detach().clone().requires_grad_(True)
        net.zero_grad(set_to_none=True)
        logits = net(x_img, clinical_tensor)
        logits[0, target_idx].backward()

        if not acts or not grads:
            return crop_rgb, None

        act = acts[-1].detach()
        grad = grads[-1].detach()

        grad_2 = grad.pow(2)
        grad_3 = grad.pow(3)
        sum_act = torch.sum(act, dim=(2, 3), keepdim=True)
        alphas = grad_2 / (2.0 * grad_2 + sum_act * grad_3 + 1e-7)

        weights = torch.sum(alphas * F.relu(grad), dim=(2, 3), keepdim=True)
        cam = F.relu(torch.sum(weights * act, dim=1, keepdim=True))
        cam_np = cam.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)

        cmin, cmax = float(cam_np.min()), float(cam_np.max())
        cam_np = (cam_np - cmin) / (cmax - cmin + 1e-8) if cmax > cmin else np.zeros_like(cam_np)

        ch, cw, _ = crop_rgb.shape
        cam_resized = np.clip(cv2.resize(cam_np, (cw, ch), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)

        focus_score = None
        if lesion_box_in_full is not None and crop_box is not None:
            lx1, ly1, lx2, ly2 = lesion_box_in_full
            cx1, cy1, _, _ = crop_box
            pad = max(14, int(max(lx2 - lx1, ly2 - ly1) * 0.5))
            rx1 = max(0, lx1 - cx1 - pad)
            ry1 = max(0, ly1 - cy1 - pad)
            rx2 = min(cw, lx2 - cx1 + pad)
            ry2 = min(ch, ly2 - cy1 + pad)
            if rx2 > rx1 and ry2 > ry1:
                hot_mask = cam_resized >= 0.5
                total_hot = float(np.sum(hot_mask)) + 1e-6
                in_lesion_hot = float(np.sum(hot_mask[ry1:ry2, rx1:rx2]))
                focus_score = round(in_lesion_hot / total_hot, 2)

        heatmap_bgr = cv2.applyColorMap(np.uint8(255.0 * cam_resized), cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        w_map = np.clip((cam_resized ** 1.25) * alpha * 1.4, 0.0, alpha)[..., None]
        overlay = np.clip(crop_rgb.astype(np.float32) * (1.0 - w_map) + heatmap_rgb * w_map, 0, 255).astype(np.uint8)
        return overlay, focus_score
    except Exception:
        return crop_rgb, None
    finally:
        h_fwd.remove()


# =========================================================
# 5. ГЕНЕРАЦИЯ PDF-ОТЧЁТА ДЛЯ ВРАЧА
# =========================================================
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
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, f"Malignancy Risk Score: {info_dict['score_pct']}% ({info_dict['priority_en']})", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Model Pattern Breakdown: {info_dict['pattern_en']}", ln=True)
    pdf.cell(0, 6, f"Patient Age: {info_dict['age']} | Skin Phototype: {info_dict['fitz']}", ln=True)
    pdf.cell(0, 6, f"Measured Lesion Diameter (10mm ref): {info_dict['diameter']}", ln=True)
    pdf.cell(0, 6, f"Reported Symptoms: {info_dict['symptoms']}", ln=True)
    if info_dict["focus_score"] is not None:
        pdf.cell(0, 6, f"Grad-CAM++ Lesion Focus Score: {int(info_dict['focus_score'] * 100)}%", ln=True)
    if info_dict["duck_sim"] is not None:
        pdf.cell(0, 6, f"Ugly Duckling Cosine Similarity: {info_dict['duck_sim']:.2f}", ln=True)
    pdf.ln(5)
    y_img = pdf.get_y() + 2
    pdf.image("/tmp/measured.jpg", x=15, y=y_img, w=85)
    pdf.image("/tmp/gradcam.jpg", x=110, y=y_img, w=85)
    return bytes(pdf.output())


# =========================================================
# 6. ИНТЕРФЕЙС STREAMLIT
# =========================================================
lang = st.selectbox("Language / Тіл / Язык", ["Русский", "Қазақша", "English"])
T = TEXTS[lang]
lang_code = LANG_CODE_MAP[lang]

st.title(T["title"])
st.caption(T["subtitle"])
if has_trained_weights:
    st.success(T["weights_ok"].format(name=loaded_weights_name, low=low_thr, high=high_thr))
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

    # 1. Верифицированный поиск эталона 10x10 мм и локального очага (родинки)
    ref_info = detect_reference_square_verified(proc_rgb)
    lesion_info = detect_lesion_verified(
        proc_rgb,
        ref_bbox=ref_info["bbox"],
        px_per_mm=ref_info["px_per_mm"],
    )

    measured_rgb = proc_rgb.copy()
    if ref_info["found"] and ref_info["bbox"] is not None:
        rx1, ry1, rx2, ry2 = ref_info["bbox"]
        cv2.rectangle(measured_rgb, (rx1, ry1), (rx2, ry2), (0, 200, 90), 3)
        cv2.putText(
            measured_rgb, "10mm Ref", (rx1, max(22, ry1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 90), 2
        )

    diameter_mm = lesion_info["diameter_mm"]
    if lesion_info["verified"] and lesion_info["lesion_box"] is not None:
        lx1, ly1, lx2, ly2 = lesion_info["lesion_box"]
        cv2.rectangle(measured_rgb, (lx1, ly1), (lx2, ly2), (235, 65, 65), 3)
        label_txt = f"{diameter_mm} mm" if diameter_mm is not None else "Lesion"
        cv2.putText(
            measured_rgb, label_txt, (lx1, min(measured_rgb.shape[0] - 10, ly2 + 22)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (235, 65, 65), 2
        )

    c1, c2 = st.columns(2)
    c1.image(measured_rgb, caption=T["cap_meas"], use_container_width=True)
    c2.image(lesion_info["crop_rgb"], caption=T["cap_crop"], use_container_width=True)

    if ref_info["found"] and diameter_mm is not None:
        st.info(T["size_ok"].format(mm=diameter_mm))
    elif not ref_info["found"]:
        st.caption(T["size_no"])
    if not lesion_info["verified"]:
        st.warning(T["lesion_fallback"])

    # 2. Симптом гадкого утёнка (сравниваем именно сфокусированные кропы!)
    crop_tensor = IMG_TRANSFORM(Image.fromarray(lesion_info["crop_rgb"])).unsqueeze(0)
    cos_sim = None
    if ref_mole_file is not None:
        ref_raw = np.array(Image.open(ref_mole_file).convert("RGB"))
        ref_crop = detect_lesion_verified(ref_raw)["crop_rgb"]
        ref_tensor = IMG_TRANSFORM(Image.fromarray(ref_crop)).unsqueeze(0)
        with torch.no_grad():
            emb_target = model.extract_visual_embedding(crop_tensor)
            emb_ref = model.extract_visual_embedding(ref_tensor)
            cos_sim = float(F.cosine_similarity(emb_target, emb_ref).item())
        st.caption(f"Ugly Duckling Cosine Similarity: {cos_sim:.2f}")

    # 3. Порядок клинических признаков строго как при обучении в Colab:
    #    [age_norm, itch, grew, hurt, changed, bleed]
    clin_tensor = torch.tensor(
        [[float(age) / 100.0, float(itch), float(grew), float(hurt), float(changed), float(bleed)]],
        dtype=torch.float32,
    )

    # Инференс с TTA (оригинал + зеркальное отражение)
    with torch.no_grad():
        p1 = F.softmax(model(crop_tensor, clin_tensor), dim=1)
        p2 = F.softmax(model(torch.flip(crop_tensor, dims=[3]), clin_tensor), dim=1)
        probs = (0.5 * (p1 + p2))[0].cpu().numpy()

    mal_idxs = [i for i, name in enumerate(active_class_names) if name in ("BCC", "MEL", "SCC")]
    p_malignant = float(probs[mal_idxs].sum()) if mal_idxs else float(np.max(probs))

    # Небольшая поправка по правилу ABCDE (D >= 6 мм), т.к. размер в мм не подавался в нейросеть
    size_bonus = 0.04 if (diameter_mm is not None and diameter_mm >= 6.0) else 0.0
    final_score = float(np.clip(p_malignant + size_bonus, 0.01, 0.99))

    # 4. Grad-CAM++ по ведущему классу (при повышенном риске — по ведущему злокачественному классу)
    if final_score >= low_thr and mal_idxs:
        cam_target_idx = mal_idxs[int(np.argmax(probs[mal_idxs]))]
    else:
        cam_target_idx = int(np.argmax(probs))

    gradcam_rgb, focus_score = run_multimodal_gradcam_pp(
        net=model,
        crop_tensor=crop_tensor,
        clinical_tensor=clin_tensor,
        crop_rgb=lesion_info["crop_rgb"],
        target_idx=cam_target_idx,
        lesion_box_in_full=lesion_info["lesion_box"],
        crop_box=lesion_info["crop_box"],
    )
    st.image(gradcam_rgb, caption=T["cap_cam"], use_container_width=True)
    if focus_score is not None:
        if focus_score >= 0.30:
            st.caption(T["focus_ok"].format(pct=int(round(focus_score * 100))))
        else:
            st.warning(T["focus_low"].format(pct=int(round(focus_score * 100))))

    # 5. Вывод триажа по откалиброванным порогам (0.30 / 0.55) и паттернов
    st.subheader(T["sec3"])
    st.progress(final_score, text=f"{T['idx']}: {final_score * 100:.0f}%")

    if final_score >= high_thr:
        st.error(T["high"])
        priority_en = "HIGH PRIORITY"
    elif final_score >= low_thr:
        st.warning(T["mid"])
        priority_en = "MODERATE PRIORITY"
    else:
        st.success(T["low"])
        priority_en = "LOW PRIORITY"

    diag_msg, pdf_pattern_en = format_verified_diagnosis_report(
        probs=probs,
        lang_code=lang_code,
        class_names=active_class_names,
        conf_threshold=0.50,
    )
    st.write(T["patterns_title"])
    st.info(diag_msg)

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
            "pattern_en": pdf_pattern_en,
            "age": age,
            "fitz": fitzpatrick,
            "diameter": f"{diameter_mm} mm" if diameter_mm is not None else "Not calibrated",
            "symptoms": ", ".join(active_symptoms) if active_symptoms else "None reported",
            "focus_score": focus_score,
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
