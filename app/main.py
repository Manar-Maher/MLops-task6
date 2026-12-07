import shutil
import subprocess
from contextlib import closing
from io import BytesIO
from pathlib import Path
from threading import Lock

import gradio as gr
import pypdfium2 as pdfium
import requests
from fastapi import FastAPI
from pypdf import PdfReader
from pypdf.errors import PdfReadError

MODEL = "qwen3:4b"
LOCAL_OLLAMA_ENDPOINT = "http://127.0.0.1:11434/api/generate"
PDF_RENDER_LOCK = Lock()


def read_scanned_pages(pdf_path, pages, tesseract):
    with PDF_RENDER_LOCK, pdfium.PdfDocument(pdf_path) as pdf:
        for index, text in enumerate(pages):
            if text:
                continue

            with closing(pdf[index]) as page, closing(page.render(scale=2.5)) as bitmap:
                with BytesIO() as image:
                    bitmap.to_pil().save(image, format="PNG")
                    scanned_page = image.getvalue()

            result = subprocess.run(
                [tesseract, "stdin", "stdout", "-l", "eng"],
                input=scanned_page,
                capture_output=True,
                check=True,
                timeout=60,
            )
            pages[index] = result.stdout.decode("utf-8").strip()


def generate_quiz(notes: str, pdf_path: str | None = None):
    notes = (notes or "").strip()
    if pdf_path:
        try:
            pdf = PdfReader(pdf_path)
            pages = [(page.extract_text() or "").strip() for page in pdf.pages]
        except (OSError, PdfReadError):
            return "Could not read the PDF. Try an unlocked PDF or paste your notes."

        if "" in pages:
            tesseract = shutil.which("tesseract")
            windows_path = Path("C:/Program Files/Tesseract-OCR/tesseract.exe")
            if not tesseract and windows_path.is_file():
                tesseract = str(windows_path)

            if tesseract:
                try:
                    read_scanned_pages(pdf_path, pages, tesseract)
                except (OSError, subprocess.SubprocessError, pdfium.PdfiumError):
                    return "Could not read the scanned pages. Try a clearer scan or paste your notes."
            elif not any(pages):
                return "This scanned PDF needs Tesseract OCR. Install it or paste your notes."

        pdf_text = "\n\n".join(text for text in pages if text)
        if not pdf_text:
            return "No text could be read from this PDF. Try a clearer scan or paste your notes."

        notes = f"{pdf_text}\n\n{notes}".strip()

    if not notes:
        return "Upload a lecture PDF or paste your notes."

    data = {
        "model": MODEL,
        "system": (
            "Make a practice quiz using the lecture notes as your source. "
            "Write up to five questions on different points and use fewer if the notes are short. "
            "Give each question four plausible choices and exactly one correct answer supported by the notes. "
            "Vary the position of the correct answer. Label the choices A, B, C, and D. "
            "Start with question 1 and show only the questions and the answer key. "
            "Put the correct letter and a one-sentence reason for each answer in the key. "
            "If the notes do not support any questions, ask for more lecture notes."
        ),
        "prompt": f"Lecture notes:\n{notes}",
        "stream": False,
        "think": False,
        "options": {"num_ctx": 16384},
    }

    try:
        response = requests.post(LOCAL_OLLAMA_ENDPOINT, json=data, timeout=180)
        response.raise_for_status()
        text = response.json().get("response") or ""
    except requests.exceptions.RequestException as error:
        return f"Ollama request failed: {error}"

    quiz = text.rsplit("</think>", 1)[-1].strip()
    if not quiz or quiz.startswith("<think>"):
        return "Qwen did not finish the quiz. Try again."
    return quiz


gui = gr.Interface(
    fn=generate_quiz,
    inputs=[
        gr.Textbox(lines=8, label="Lecture notes"),
        gr.File(label="Lecture PDF (optional)", file_types=[".pdf"], type="filepath"),
    ],
    outputs=gr.Textbox(lines=16, label="Practice quiz"),
    title="Lecture Quiz Assistant",
    description="Upload a lecture PDF or paste your notes to make a short practice quiz.",
    submit_btn="Generate quiz",
    examples=[
        [
            "Training data is used to fit a model. Validation data helps select hyperparameters. "
            "Test data measures final performance. Data leakage occurs when information "
            "that would be unavailable at prediction time influences model training.",
            None,
        ],
    ],
    analytics_enabled=False,
)

app = FastAPI()
app = gr.mount_gradio_app(app, gui, path="/")
