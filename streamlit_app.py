import os
import re
from typing import List, Tuple

import cv2
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from PIL import Image, ImageOps

from rag_groq import Chunk, ask_groq, build_chunks, build_index, embed_chunks, load_records, retrieve


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(BASE_DIR, ".env")
DATASET_PATH = os.path.join(BASE_DIR, "MathQuest.json")

# Load GROQ_API_KEY from .env near this app file.
load_dotenv(dotenv_path=ENV_PATH)


@st.cache_resource(show_spinner=True)
def build_rag_resources(json_path: str, embed_model: str):
    records = load_records(json_path)
    chunks = build_chunks(records)
    vectors = embed_chunks(chunks, embed_model)
    index = build_index(vectors)
    return chunks, index


def render_sources(results: List[Tuple[Chunk, float]]) -> None:
    st.subheader("Retrieved Context")
    for i, (chunk, score) in enumerate(results, start=1):
        with st.expander(
            f"{i}. score={score:.4f} | chapter={chunk.metadata.get('chapter', '')} | title={chunk.metadata.get('title', '')}",
            expanded=False,
        ):
            st.write(chunk.text)


@st.cache_resource(show_spinner=False)
def get_ocr_reader():
    # Lazy import so app can still run even when OCR is not used.
    import easyocr

    return easyocr.Reader(["en"], gpu=False)


@st.cache_resource(show_spinner=False)
def get_pix2tex_model():
    # Optional math OCR model for cleaner LaTeX extraction.
    from pix2tex.cli import LatexOCR

    return LatexOCR()


def preprocess_variants(image_np: np.ndarray) -> List[np.ndarray]:
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)

    # Upscale for better OCR on small symbols like x^2 and integral signs.
    upscaled = cv2.resize(
        gray,
        None,
        fx=2.0,
        fy=2.0,
        interpolation=cv2.INTER_CUBIC,
    )

    denoised = cv2.bilateralFilter(upscaled, d=7, sigmaColor=50, sigmaSpace=50)
    adaptive = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )
    otsu = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    return [image_np, upscaled, adaptive, otsu]


def _join_by_layout(ocr_items: List[Tuple]) -> str:
    # easyocr detail=1 returns: [bbox, text, confidence]
    cleaned = []
    for item in ocr_items:
        if len(item) < 3:
            continue
        bbox, text, conf = item
        txt = str(text).strip()
        if not txt:
            continue
        y = int(min(p[1] for p in bbox))
        x = int(min(p[0] for p in bbox))
        cleaned.append((y, x, txt, float(conf)))

    cleaned.sort(key=lambda t: (t[0], t[1]))
    lines = [c[2] for c in cleaned]
    return "\n".join(lines).strip()


def _score_text(text: str) -> int:
    # Prefer longer text with math symbols and low garbage ratio.
    if not text:
        return -10_000

    math_hits = len(re.findall(r"[=+\-*/^()\[\]{}]|dx|dy|integral|int|[0-9]", text, flags=re.I))
    bad_hits = len(re.findall(r"[^a-zA-Z0-9\s=+\-*/^()\[\]{}.,:;!?$\\]", text))
    return len(text) + (3 * math_hits) - (2 * bad_hits)


def _normalize_math_text(text: str) -> str:
    txt = text
    txt = re.sub(r"\s+", " ", txt).strip()
    txt = txt.replace("∫", "integral ")
    txt = txt.replace("|", "1")
    txt = txt.replace("O", "0") if re.search(r"\dO|O\d", txt) else txt
    txt = txt.replace("l", "1") if re.fullmatch(r"[l1I|]+", txt) else txt
    return txt


def extract_text_easyocr(uploaded_file) -> str:
    image = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image)
    reader = get_ocr_reader()

    candidates: List[str] = []
    for variant in preprocess_variants(image_np):
        items = reader.readtext(variant, detail=1, paragraph=False, decoder="beamsearch")
        text = _join_by_layout(items)
        text = _normalize_math_text(text)
        if text:
            candidates.append(text)

    if not candidates:
        return ""

    best = max(candidates, key=_score_text)
    return best


def extract_latex_pix2tex(uploaded_file) -> str:
    image = Image.open(uploaded_file).convert("RGB")
    model = get_pix2tex_model()

    # Run on RGB and grayscale variants and keep the cleaner output.
    candidates = []
    for variant in (image, ImageOps.grayscale(image)):
        try:
            pred = str(model(variant)).strip()
        except Exception:
            pred = ""
        if pred:
            candidates.append(pred)

    if not candidates:
        return ""

    def latex_score(s: str) -> int:
        math_marks = len(re.findall(r"\\|\^|_|\{|\}|\(|\)|\d|[=+\-*/]", s))
        return len(s) + (4 * math_marks)

    return max(candidates, key=latex_score)


def merge_question_and_latex(question_text: str, latex_text: str) -> str:
    q = (question_text or "").strip()
    ltx = (latex_text or "").strip()

    if not q and not ltx:
        return ""
    if q and not ltx:
        return q
    if ltx and not q:
        return f"Extracted expression (LaTeX): {ltx}"

    readable_lines = [line.strip() for line in q.splitlines() if re.search(r"[A-Za-z]{3,}", line)]
    prompt_text = " ".join(readable_lines[:2]).strip() or "Solve the following expression:"
    return f"{prompt_text}\nExtracted expression (LaTeX): {ltx}"


def extract_text_from_image(uploaded_file, engine: str) -> str:
    if engine == "EasyOCR":
        return extract_text_easyocr(uploaded_file)

    if engine == "Pix2Tex":
        return extract_latex_pix2tex(uploaded_file)

    # Auto: combine plain-text OCR and formula OCR.
    easy = extract_text_easyocr(uploaded_file)
    latex = extract_latex_pix2tex(uploaded_file)
    return merge_question_and_latex(easy, latex)


def main() -> None:
    st.set_page_config(page_title="MathQuest RAG", page_icon="M", layout="wide")
    st.title("MathQuest RAG ")
    

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        st.error("Missing GROQ_API_KEY. Add it in .env file.")
        st.stop()

    with st.sidebar:
        st.header("Settings")
        embed_model = st.text_input(
            "Embedding Model",
            value="sentence-transformers/all-MiniLM-L6-v2",
        )
        llm_model = st.text_input("Groq Model", value="llama-3.3-70b-versatile")
        top_k = st.slider("Top K", min_value=1, max_value=10, value=4)
        dataset_path = st.text_input("Dataset Path", value=DATASET_PATH)
        ocr_engine = st.selectbox("OCR Engine", ["Auto (Pix2Tex + EasyOCR)", "EasyOCR", "Pix2Tex"], index=0)

    if "query_text" not in st.session_state:
        st.session_state.query_text = ""

    try:
        chunks, index = build_rag_resources(dataset_path, embed_model)
    except Exception as exc:
        st.error(f"Failed to build RAG resources: {exc}")
        st.stop()

    st.subheader("Input")
    uploaded_image = st.file_uploader(
        "Upload question image (jpg, jpeg, png)",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_image is not None:
        st.image(uploaded_image, caption="Uploaded Question Image", width="stretch")
        if st.button("Extract Question from Image"):
            try:
                with st.spinner("Extracting text from image..."):
                    engine_map = {
                        "Auto (Pix2Tex + EasyOCR)": "Auto",
                        "EasyOCR": "EasyOCR",
                        "Pix2Tex": "Pix2Tex",
                    }
                    extracted = extract_text_from_image(uploaded_image, engine_map[ocr_engine])
                if extracted:
                    st.session_state.query_text = extracted
                    st.success("Question extracted successfully.")
                else:
                    st.warning("No readable text found in the image.")
            except ModuleNotFoundError as exc:
                st.error(f"OCR dependency missing: {exc}. Install pix2tex to use selected engine.")
            except Exception as exc:
                st.error(f"OCR failed: {exc}")

    query = st.text_area(
        "Ask a math question",
        placeholder="Example: Find the probability of drawing a black card from a 52 card deck.",
        height=120,
        key="query_text",
    )

    if st.button("Get Answer", type="primary"):
        q = query.strip()
        if not q:
            st.warning("Please enter a question.")
            st.stop()

        try:
            with st.spinner("Retrieving relevant chunks..."):
                results = retrieve(
                    query=q,
                    chunks=chunks,
                    index=index,
                    embed_model_name=embed_model,
                    top_k=top_k,
                )

            with st.spinner("Generating answer from Groq..."):
                answer = ask_groq(q, results, llm_model)

            st.subheader("RAG Answer")
            st.write(answer)
            render_sources(results)
        except Exception as exc:
            st.error(f"Request failed: {exc}")


if __name__ == "__main__":
    main()
