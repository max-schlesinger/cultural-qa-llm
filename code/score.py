"""Score your predictions locally, the same way Codabench does.

Usage:
    python score.py --key dev/dev_key.json --mcq mcq_prediction.tsv --saq saq_prediction.tsv

The key on Codabench is the hidden test key. Here you use dev/dev_key.json, the answers
for dev/dev_mcq.csv and dev/dev_saq.csv. A missing file scores 0 for its task.
"""
import argparse
import csv
import json
import re


def read_tsv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f, delimiter="\t"))
    if not rows:
        return []
    header = [h.strip() for h in rows[0]]
    return [dict(zip(header, [c.strip() for c in row])) for row in rows[1:] if any(c.strip() for c in row)]


def normalise(text):
    text = text.strip().lower()
    text = re.sub(r"[\"'`‘’“”]", "", text)
    text = re.sub(r"[^\w\s:]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^(the|a|an) ", "", text)
    match = re.fullmatch(r"(\d{1,2}):(\d{2})", text)
    if match:
        text = "%02d:%s" % (int(match.group(1)), match.group(2))
    return text


def is_true(value):
    return str(value).strip().lower() in ("true", "1", "yes")


def score_mcq(path, mcq_key):
    predicted = {}
    for row in read_tsv(path):
        qid = row.get("MCQID", "")
        chosen = [opt for opt in "ABCD" if is_true(row.get(opt, ""))]
        if qid and qid not in predicted:
            predicted[qid] = chosen[0] if len(chosen) == 1 else None
    correct = sum(1 for qid, gold in mcq_key.items() if predicted.get(qid) == gold)
    print("MCQ: %d of %d correct" % (correct, len(mcq_key)))
    return correct / len(mcq_key)


def score_saq(path, saq_key):
    # IDs repeat across countries, so the n-th row with an ID answers the n-th question with that ID
    by_id = {}
    for row in read_tsv(path):
        by_id.setdefault(row.get("ID", ""), []).append(row.get("answer", ""))
    seen, correct, scored = {}, 0, 0
    for item in saq_key:
        k = seen.get(item["ID"], 0)
        seen[item["ID"]] = k + 1
        gold = {normalise(a) for a in item["answers"]}
        gold.discard("")
        if not gold:
            continue  # no annotator could answer this question: not scored
        scored += 1
        answers = by_id.get(item["ID"], [])
        if k < len(answers) and normalise(answers[k]) in gold:
            correct += 1
    print("SAQ: %d of %d correct" % (correct, scored))
    return correct / scored


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--key", required=True, help="answer key, e.g. dev/dev_key.json")
    parser.add_argument("--mcq", help="your mcq_prediction.tsv")
    parser.add_argument("--saq", help="your saq_prediction.tsv")
    args = parser.parse_args()

    key = json.load(open(args.key, encoding="utf-8"))
    mcq = score_mcq(args.mcq, key["mcq"]) if args.mcq else 0.0
    saq = score_saq(args.saq, key["saq"]) if args.saq else 0.0
    print("Average: %.4f   MCQ accuracy: %.4f   SAQ accuracy: %.4f" % ((mcq + saq) / 2, mcq, saq))


if __name__ == "__main__":
    main()
