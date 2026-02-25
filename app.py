from flask import Flask, render_template, request, send_from_directory
import os

from pdf_utils.extract_text import extract_text_from_pdf
from pdf_utils.extract_images import extract_images_from_pdf
from ai_engine.summarizer import summarize_text
from ai_engine.chat_engine import answer_question

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
IMAGE_FOLDER = "static/diagrams"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(IMAGE_FOLDER, exist_ok=True)

# Simple in-memory cache (acceptable for demo / mini project)
PDF_TEXT_CACHE = ""

@app.route("/", methods=["GET", "POST"])
def index():
    global PDF_TEXT_CACHE

    if request.method == "POST":
        pdf = request.files.get("pdf")

        if not pdf:
            return "No file uploaded", 400

        pdf_path = os.path.join(UPLOAD_FOLDER, pdf.filename)
        pdf.save(pdf_path)

        # Extract text
        text = extract_text_from_pdf(pdf_path)
        PDF_TEXT_CACHE = text

        # Extract diagrams
        images = extract_images_from_pdf(pdf_path, IMAGE_FOLDER)

        # Generate summary
        summary = summarize_text(text)

        return render_template(
            "result.html",
            summary=summary,
            images=images,
            pdf_filename=pdf.filename   # ✅ REQUIRED for PDF viewer
        )

    return render_template("upload.html")


@app.route("/chat", methods=["POST"])
def chat():
    question = request.form.get("question", "").strip()

    if not question:
        return "Please enter a valid question."

    answer = answer_question(PDF_TEXT_CACHE, question)
    return answer


@app.route("/view-pdf/<filename>")
def view_pdf(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


if __name__ == "__main__":
    app.run(debug=True)