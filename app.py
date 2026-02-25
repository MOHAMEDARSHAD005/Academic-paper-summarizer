from flask import Flask, render_template, request
import os
from pdf_utils.extract_text import extract_text_from_pdf
from pdf_utils.extract_images import extract_images_from_pdf
from ai_engine.summarizer import summarize_text
from ai_engine.chat_engine import answer_question
from ai_engine.chat_engine import answer_question

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
IMAGE_FOLDER = "static/diagrams"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(IMAGE_FOLDER, exist_ok=True)

PDF_TEXT_CACHE = ""  # used for chat

@app.route("/", methods=["GET", "POST"])
def index():
    global PDF_TEXT_CACHE

    if request.method == "POST":
        pdf = request.files["pdf"]
        pdf_path = os.path.join(UPLOAD_FOLDER, pdf.filename)
        pdf.save(pdf_path)

        # Extract text
        text = extract_text_from_pdf(pdf_path)
        PDF_TEXT_CACHE = text

        # Extract images
        images = extract_images_from_pdf(pdf_path, IMAGE_FOLDER)

        # Summarize
        summary = summarize_text(text)

        return render_template(
            "result.html",
            summary=summary,
            images=images
        )

    return render_template("upload.html")


@app.route("/chat", methods=["POST"])
def chat():
    question = request.form["question"]
    answer = answer_question(PDF_TEXT_CACHE, question)
    return answer


if __name__ == "__main__":
    app.run(debug=True)