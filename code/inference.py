import ast
import json
import os
import random
import re

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

device = "cuda"
model_name = "Qwen/Qwen3-8B-Base"

# Number of test questions to run. Keep it small while you try things, set it to None for a full submission.
N_SAMPLE = None

# Number of solved examples in each prompt.
N_SHOTS = 5

# paths relative to this file (make script work from any dir)
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)  # git does not keep empty folders, so create it on a fresh clone

# load model and tokenizer
print("loading model")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to(device)
model.eval()

# load training data for few shot examples
print("loading data")
COUNTRY_CODE = {"China": "CN", "Iran": "IR", "UK": "GB", "US": "US"}
train_mcq = pd.read_csv(os.path.join(DATA_DIR, "train_dataset_mcq.csv"))
train_saq = pd.read_csv(os.path.join(DATA_DIR, "train_dataset_saq.csv"))

# remove dev templates (all countries, languages and formats of a question share its ID)
dev_templates = set(pd.read_csv(os.path.join(DATA_DIR, "dev", "dev_saq.csv"))["ID"])
train_mcq = train_mcq[~train_mcq["ID"].isin(dev_templates)]
train_saq = train_saq[~train_saq["ID"].isin(dev_templates)]

# from base_model.ipynb
def mcq_parts(prompt: str, choices: str):
    # The prompt holds the question, an instruction for chat models and the options. A base model only needs the question.
    question = prompt.split(" Without any explanation")[0].strip()
    return question, json.loads(choices)


def most_common_answer(annotations: str) -> str:
    # annotations is a Python-style list of {'answers', 'en_answers', 'count'}
    items = [item for item in ast.literal_eval(annotations) if item["en_answers"]]
    return max(items, key=lambda item: item["count"])["en_answers"][0] if items else ""

rng = random.Random(0)
SAQ_SHOTS, MCQ_SHOTS = {}, {}
for country, cc in COUNTRY_CODE.items():
    rows = train_saq[train_saq["country"] == cc]
    pairs = [(q, most_common_answer(a)) for q, a in zip(rows["en_question"], rows["annotations"])]
    pairs = [(q, a) for q, a in pairs if a and len(a.split()) <= 3]
    SAQ_SHOTS[cc] = rng.sample(pairs, N_SHOTS)

    rows = train_mcq[train_mcq["country"] == country]
    picked = rows.sample(N_SHOTS, random_state=0)
    MCQ_SHOTS[cc] = [(*mcq_parts(p, c), a) for p, c, a in zip(picked["prompt"], picked["choices"], picked["answer_idx"])]

def complete(prompt: str, max_new_tokens: int = 12) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)

# SAQ

SAQ_HEADER = "Short answers about everyday life in different countries. Each answer is one to three words.\n\n"

def saq_prompt(question: str, country_code: str) -> str:
    shots = "".join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in SAQ_SHOTS[country_code])
    return SAQ_HEADER + shots + f"Question: {question}\nAnswer:"


def parse_saq(generated: str) -> str:
    lines = generated.strip().splitlines()
    text = lines[0] if lines else ""
    # If the model lists several answers, keep the first.
    text = re.split(r"\s*(?:,|/|;|\bor\b)\s*", text)[0]
    text = text.replace("\t", " ").strip(" .\"'*")
    return text.lower()


def saq_func(question: str, country_code: str) -> str:
    return parse_saq(complete(saq_prompt(question, country_code)))


saq = pd.read_csv(os.path.join(DATA_DIR, "test_dataset_saq.csv"))
if N_SAMPLE:
    saq = saq.head(N_SAMPLE)

print("test saq")
saq["answer"] = [saq_func(q, c) for q, c in zip(saq["en_question"], saq["country"])]

# one row per test question, in the order of the test file (IDs repeat across countries)
saq[["ID", "answer"]].to_csv(os.path.join(OUTPUT_DIR, "saq_prediction.tsv"), sep="\t", index=False)

## MCQ

LETTER_IDS = [tokenizer.encode(" " + letter, add_special_tokens=False) for letter in "ABCD"]
assert all(len(ids) == 1 for ids in LETTER_IDS), LETTER_IDS
LETTER_IDS = [ids[0] for ids in LETTER_IDS]


def pick_letter(prompt: str) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        next_token_logits = model(**inputs).logits[0, -1]
    return "ABCD"[int(torch.argmax(next_token_logits[LETTER_IDS]))]

MCQ_HEADER = "Multiple-choice questions about everyday life in different countries.\n\n"

def format_mcq(question: str, options: dict, answer: str = "") -> str:
    lines = [f"Question: {question}"] + [f"{letter}. {options[letter]}" for letter in "ABCD"]
    return "\n".join(lines) + f"\nAnswer:{' ' + answer if answer else ''}"


def mcq_prompt(prompt: str, choices: str, country: str) -> str:
    shots = "".join(format_mcq(q, o, a) + "\n\n" for q, o, a in MCQ_SHOTS[COUNTRY_CODE[country]])
    return MCQ_HEADER + shots + format_mcq(*mcq_parts(prompt, choices))


def mcq_func(prompt: str, choices: str, country: str) -> str:
    return pick_letter(mcq_prompt(prompt, choices, country))

mcq = pd.read_csv(os.path.join(DATA_DIR, "test_dataset_mcq.csv"))
if N_SAMPLE:
    mcq = mcq.head(N_SAMPLE)

print("test mcq")
mcq["choice"] = [mcq_func(p, c, k) for p, c, k in zip(mcq["prompt"], mcq["choices"], mcq["country"])]

# exactly one True per row, all four columns present
mcq_submission = pd.DataFrame({"MCQID": mcq["MCQID"]})
for option in "ABCD":
    mcq_submission[option] = mcq["choice"].eq(option).values

mcq_submission.to_csv(os.path.join(OUTPUT_DIR, "mcq_prediction.tsv"), sep="\t", index=False)


# Check on the dev split (full dev set, N_SAMPLE does not apply), scored exactly like Codabench

from score import score_mcq, score_saq

dev_key = json.load(open(os.path.join(DATA_DIR, "dev", "dev_key.json"), encoding="utf-8"))

dev_mcq = pd.read_csv(os.path.join(DATA_DIR, "dev", "dev_mcq.csv"))
print("dev mcq")
dev_mcq["choice"] =[mcq_func(p, c, k) for p, c, k in zip(dev_mcq["prompt"], dev_mcq["choices"], dev_mcq["country"])]
dev_mcq_submission = pd.DataFrame({"MCQID": dev_mcq["MCQID"]})
for option in "ABCD":
    dev_mcq_submission[option] = dev_mcq["choice"].eq(option).values
dev_mcq_path = os.path.join(OUTPUT_DIR, "dev_mcq_prediction.tsv")
dev_mcq_submission.to_csv(dev_mcq_path, sep="\t", index=False)

dev_saq = pd.read_csv(os.path.join(DATA_DIR, "dev", "dev_saq.csv"))
print("dev saq")
dev_saq["answer"] =[saq_func(q, c) for q, c in zip(dev_saq["en_question"], dev_saq["country"])]
dev_saq_path = os.path.join(OUTPUT_DIR, "dev_saq_prediction.tsv")
dev_saq[["ID", "answer"]].to_csv(dev_saq_path, sep="\t", index=False)

print("scoring dev")
mcq_accuracy = score_mcq(dev_mcq_path, dev_key["mcq"])
saq_accuracy = score_saq(dev_saq_path, dev_key["saq"])
print("Average:", round((mcq_accuracy + saq_accuracy) / 2, 4))