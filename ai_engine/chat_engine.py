from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from ai_engine.context_retriever import get_relevant_context

MODEL_NAME = "google/flan-t5-base"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

def answer_question(full_text, question):
    context = get_relevant_context(full_text, question)

    if not context.strip():
        return "The paper does not provide enough information to answer this question."

    prompt = f"""
Answer the question using ONLY the information provided below.
If the information is insufficient, say so clearly.
Avoid repetition. Be concise but complete.

Context:
{context}

Question:
{question}

Answer:
"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    )

    outputs = model.generate(
        inputs["input_ids"],
        max_length=120,            # ⬅️ short answers
        min_length=40,
        num_beams=4,
        repetition_penalty=2.0,    # ⬅️ KEY FIX
        no_repeat_ngram_size=3,    # ⬅️ KEY FIX
        do_sample=False,           # ⬅️ deterministic
        early_stopping=True
    )

    answer = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return answer