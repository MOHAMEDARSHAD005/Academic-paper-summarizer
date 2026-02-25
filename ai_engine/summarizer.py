from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

MODEL_NAME = "facebook/bart-large-cnn"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

def chunk_text(text, max_tokens=800):
    words = text.split()
    chunks = []
    current = []

    for word in words:
        current.append(word)
        if len(current) >= max_tokens:
            chunks.append(" ".join(current))
            current = []

    if current:
        chunks.append(" ".join(current))

    return chunks


def summarize_text(text):
    chunks = chunk_text(text)
    summaries = []

    for chunk in chunks:
        inputs = tokenizer(
            chunk,
            return_tensors="pt",
            truncation=True,
            max_length=1024
        )

        summary_ids = model.generate(
            inputs["input_ids"],
            max_length=180,
            min_length=80,
            num_beams=4,
            length_penalty=2.0,
            early_stopping=True
        )

        summary = tokenizer.decode(
            summary_ids[0],
            skip_special_tokens=True
        )
        summaries.append(summary)

    # Combine chunk summaries
    combined_summary = " ".join(summaries)

    # Final pass summary (optional but improves coherence)
    final_inputs = tokenizer(
        combined_summary,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    )

    final_ids = model.generate(
        final_inputs["input_ids"],
        max_length=400,
        min_length=250,
        num_beams=4,
        length_penalty=1.8,
        early_stopping=True
    )

    return tokenizer.decode(final_ids[0], skip_special_tokens=True)