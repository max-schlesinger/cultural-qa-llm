import ast
import json
import os
# noinspection PyUnresolvedReferences
import pandas as pd
# noinspection PyUnresolvedReferences
from sklearn.feature_extraction.text import TfidfVectorizer
# noinspection PyUnresolvedReferences
from sklearn.metrics.pairwise import cosine_similarity

COUNTRY_CODE = {"China": "CN", "Iran": "IR", "UK": "GB", "US": "US"}
N_SHOTS = 5
SAQ_HEADER = (
    "Short answers about everyday life in different countries. "
    "Each answer is the most common answer given by people living there, in one to three words.\n\n"
)
MCQ_HEADER = (
    "Multiple-choice questions about everyday life in different countries. "
    "The correct option is the most typical answer for the country in the question.\n\n"
)

def answer_type(question: str) -> str:
    q = question.lower()
    if "arabic numerals" in q:
        return "number"
    if "hh:mm" in q:
        return "time"
    return "text"

def saq_prompt(question: str, pool: list[tuple[str, str]], n_shots: int) -> str:
    same_answer_type = [(q, a) for q, a in pool if answer_type(q) == answer_type(question)]
    # most similar question should be last example model sees
    examples = similar_questions(question, same_answer_type, n_shots)[::-1]
    shots = "".join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in examples)
    return SAQ_HEADER + shots + f"Question: {question}\nAnswer:"

def mcq_prompt(question: str, options: dict, pool: list[tuple], n_shots: int) -> str:
    # most similar question should be last example model sees
    examples = similar_questions(question, pool, n_shots)[::-1]
    shots = "".join(format_mcq(q, o, a) + "\n\n" for q, o, a in examples)
    return MCQ_HEADER + shots + format_mcq(question, options)


def similar_questions(question: str, pool: list[tuple[str, str]], k: int) -> list[tuple[str, str]]:
    if k == 0 or not pool:
        return []
    # return the k (question, answer) pairs whose questions are most similar to the question
    pool_questions = [example[0] for example in pool]
    vec = TfidfVectorizer().fit(pool_questions)
    question_vec = vec.transform([question])
    pool_vecs = vec.transform(pool_questions)

    scores = cosine_similarity(question_vec, pool_vecs)[0]
    # first indices hold highest scores
    sorted_list = scores.argsort()[::-1]
    top_indices = sorted_list[:k]

    return [pool[i] for i in top_indices]

def format_mcq(question: str, options: dict, answer: str = "") -> str:
    lines = [f"Question: {question}"] + [f"{letter}. {options[letter]}" for letter in "ABCD"]
    return "\n".join(lines) + f"\nAnswer:{' ' + answer if answer else ''}"

def mcq_parts(prompt: str, choices: str):
    # The prompt holds the question, an instruction for chat models and the options. A base model only needs the question.
    question = prompt.split(" Without any explanation")[0].strip()
    return question, json.loads(choices)

def most_common_answer(annotations: str) -> str:
    # annotations is a Python-style list of {'answers', 'en_answers', 'count'}
    items = [item for item in ast.literal_eval(annotations) if item["en_answers"]]
    return max(items, key=lambda item: item["count"])["en_answers"][0] if items else ""


def load_pools(data_dir: str) -> tuple[dict, dict]:
    train_saq = pd.read_csv(os.path.join(data_dir, "train_dataset_saq.csv"))
    train_mcq = pd.read_csv(os.path.join(data_dir, "train_dataset_mcq.csv"))

    # remove dev templates (all countries, languages and formats of a question share its ID)
    dev_templates = set(pd.read_csv(os.path.join(data_dir, "dev", "dev_saq.csv"))["ID"])
    train_saq = train_saq[~train_saq["ID"].isin(dev_templates)]
    train_mcq = train_mcq[~train_mcq["ID"].isin(dev_templates)]

    saq_pool, mcq_pool = {}, {}
    for country, cc in COUNTRY_CODE.items():
        rows = train_saq[train_saq["country"] == cc]
        pairs = [(q, most_common_answer(a)) for q, a in zip(rows["en_question"], rows["annotations"])]
        saq_pool[cc] = [(q, a) for q, a in pairs if a and len(a.split()) <= 3]

        rows = train_mcq[train_mcq["country"] == country]
        mcq_pool[cc] = [(*mcq_parts(p, c), a) for p, c, a in zip(rows["prompt"], rows["choices"], rows["answer_idx"])]
    return saq_pool, mcq_pool
