import re

def get_relevant_context(text, question, max_chunks=3):
    paragraphs = re.split(r"\n{2,}", text)

    scored = []
    q_words = set(question.lower().split())

    for p in paragraphs:
        score = sum(1 for w in q_words if w in p.lower())
        if score > 0:
            scored.append((score, p))

    scored.sort(reverse=True, key=lambda x: x[0])

    selected = [p for _, p in scored[:max_chunks]]

    return "\n".join(selected)