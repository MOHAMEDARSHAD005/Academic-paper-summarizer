from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from ai_engine.context_retriever import get_relevant_context

MODEL_NAME = "facebook/bart-large-cnn"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

def answer_question(full_text, question):
    context = get_relevant_context(full_text, question)

    prompt = f"""
Answer the following question using ONLY the provided context.
Do NOT introduce external facts, names, statistics, or references.
Explain clearly and elaborately in academic language.

Context:
{context}

Question:
{question}

Detailed Answer:
"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    )

    output_ids = model.generate(
        inputs["input_ids"],
        max_length=450,
        min_length=220,
        num_beams=5,
        length_penalty=1.1,
        early_stopping=True
    )

    return tokenizer.decode(output_ids[0], skip_special_tokens=True)