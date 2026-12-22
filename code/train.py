import os
import sys
# noinspection PyUnresolvedReferences
import pandas as pd
# noinspection PyUnresolvedReferences
import torch
from dataclasses import dataclass
# noinspection PyUnresolvedReferences
from peft import LoraConfig, get_peft_model
# noinspection PyUnresolvedReferences
from torch.nn.utils.rnn import pad_sequence
# noinspection PyUnresolvedReferences
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from prompt import COUNTRY_CODE, mcq_parts, mcq_prompt, most_common_answer, saq_prompt

MODEL_NAME = "Qwen/Qwen3-8B-Base"
N_SHOTS = 0

EPOCHS = 1
TRAIN_BATCH_SIZE = 8
GRADIENT_ACCUMULATION_STEPS = 1
LEARNING_RATE = 2e-4
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
SEED = 42

# paths relative to this file (make script work from any dir)
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_DIR, "data")

# which adapter to train
TASK = sys.argv[1]
assert TASK in ("saq", "mcq"), "task must be saq or mcq"
ADAPTER_DIR = os.path.join(PROJECT_DIR, f"lora_adapter_{TASK}")

# training data without the dev questions
print("task:", TASK)
print("loading data")
train_mcq = pd.read_csv(os.path.join(DATA_DIR, "train_dataset_mcq.csv"))
train_saq = pd.read_csv(os.path.join(DATA_DIR, "train_dataset_saq.csv"))
dev_templates = set(pd.read_csv(os.path.join(DATA_DIR, "dev", "dev_saq.csv"))["ID"])
train_mcq = train_mcq[~train_mcq["ID"].isin(dev_templates)]
train_saq = train_saq[~train_saq["ID"].isin(dev_templates)]


pairs = []
#prepare (prompt, answer) pairs for training
for country, cc in COUNTRY_CODE.items():

    if TASK == "saq":
        rows = train_saq[train_saq["country"] == cc]
        for question, annotations in zip(rows["en_question"], rows["annotations"]):
            answer = most_common_answer(annotations)
            if answer and len(answer.split()) <= 3:
                pairs.append((saq_prompt(question, [], N_SHOTS), answer))

    if TASK == "mcq":
        rows = train_mcq[train_mcq["country"] == country]
        for prompt, choices, letter in zip(rows["prompt"], rows["choices"], rows["answer_idx"]):
            question, options = mcq_parts(prompt, choices)
            pairs.append((mcq_prompt(question, options, [], N_SHOTS), letter))

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token


def tokenize_example(prompt: str, answer: str) -> dict:
    prompt_ids = tokenizer(prompt)["input_ids"]
    answer_ids = tokenizer(" " + answer + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    return {
        "input_ids": prompt_ids + answer_ids,
        "attention_mask": [1] * (len(prompt_ids) + len(answer_ids)),
        "labels": [-100] * len(prompt_ids) + answer_ids,
    }

train_dataset = [tokenize_example(prompt, answer) for prompt, answer in pairs]

@dataclass
class SupervisedDataCollator:
    # Dynamically pad inputs and keep padding/prompt labels ignored.

    tokenizer: object

    def __call__(self, features):
        input_ids = [torch.tensor(f["input_ids"], dtype=torch.long) for f in features]
        attention_masks = [torch.tensor(f["attention_mask"], dtype=torch.long) for f in features]
        labels = [torch.tensor(f["labels"], dtype=torch.long) for f in features]
        return {
            "input_ids": pad_sequence(input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id),
            "attention_mask": pad_sequence(attention_masks, batch_first=True, padding_value=0),
            "labels": pad_sequence(labels, batch_first=True, padding_value=-100),
        }


print("loading model")
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16).to("cuda")
model.config.use_cache = False

lora_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    target_modules=["q_proj", "v_proj"],
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

training_args = TrainingArguments(
    output_dir=ADAPTER_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=TRAIN_BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    learning_rate=LEARNING_RATE,
    warmup_steps=int(0.05 * EPOCHS * len(train_dataset) / (TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS)),
    lr_scheduler_type="linear",
    logging_steps=10,
    save_strategy="no",
    bf16=True,
    optim="adamw_torch",
    report_to="none",
    remove_unused_columns=False,
    seed=SEED,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    data_collator=SupervisedDataCollator(tokenizer),
)

print("training")
trainer.train()
trainer.save_model(ADAPTER_DIR)
print("saved adapter to", ADAPTER_DIR)
