# ====================================================
# QDSL.py — Question-Driven Span Labeling Model
# ====================================================

import torch
import torch.nn as nn
from transformers import BertTokenizerFast, BertModel
from torch.optim import AdamW
from torch.utils.data import DataLoader, random_split
from torch.nn.utils.rnn import pad_sequence
import json
import numpy as np
import re
import os

# ====================================================
# Dataset Helper
# ====================================================

class QDSLExample:
    def __init__(self, text, aspects, opinions):
        self.text = text
        self.aspects = aspects
        self.opinions = opinions

def load_dataset(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [QDSLExample(d["text"], d["aspects"], d["opinions"]) for d in data]

# ====================================================
# Model Definition
# ====================================================

class QDSLModel(nn.Module):
    def __init__(self, bert_name="bert-base-uncased"):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_name)
        self.dropout = nn.Dropout(0.1)
        self.start_fc = nn.Linear(self.bert.config.hidden_size, 1)
        self.end_fc = nn.Linear(self.bert.config.hidden_size, 1)

    def forward(self, ids, mask):
        out = self.bert(ids, attention_mask=mask).last_hidden_state
        out = self.dropout(out)
        start_logits = self.start_fc(out).squeeze(-1)
        end_logits = self.end_fc(out).squeeze(-1)
        return start_logits, end_logits

# ====================================================
# Training Function
# ====================================================

def train_qdsl(model, tokenizer, dataset, device, epochs=7, lr=5e-5, λ=0.5):
    model.to(device)
    optimizer = AdamW(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss()

    total_len = len(dataset)
    val_len = max(1, int(0.2 * total_len))
    train_len = total_len - val_len
    train_set, val_set = random_split(dataset, [train_len, val_len])

    def prepare_data(data):
        atse_data, owse_data = [], []
        for ex in data:
            atse_data.append((ex.text, ex.aspects))
            for (a_s, a_e), ops in zip(ex.aspects, ex.opinions):
                asp = ex.text[a_s:a_e]
                q = f"What do you think about the {asp}?"
                owse_data.append((q, ex.text, ops))
        return atse_data, owse_data

    train_atse, train_owse = prepare_data(train_set)
    val_atse, val_owse = prepare_data(val_set)

    print(f"[INFO] Training with {len(train_atse)} ATSE and {len(train_owse)} OWSE examples.")
    print(f"[INFO] Validation: {len(val_atse)} ATSE and {len(val_owse)} OWSE examples.")

    def encode_texts(batch, mode="atse"):
        ids, masks, s_labels, e_labels = [], [], [], []
        for item in batch:
            if mode == "atse":
                text, spans = item
                enc = tokenizer(text, return_offsets_mapping=True, truncation=True, max_length=128)
            else:
                question, text, spans = item
                enc = tokenizer(question, text, truncation="only_second",
                                return_offsets_mapping=True, max_length=128)

            input_ids = torch.tensor(enc["input_ids"], dtype=torch.long)
            mask = torch.tensor(enc["attention_mask"], dtype=torch.long)
            s_label = torch.zeros_like(input_ids, dtype=torch.float)
            e_label = torch.zeros_like(input_ids, dtype=torch.float)

            for (s, e) in spans:
                for i, (off_s, off_e) in enumerate(enc["offset_mapping"]):
                    if off_s <= s < off_e:
                        s_label[i] = 1
                    if off_s < e <= off_e:
                        e_label[i] = 1

            ids.append(input_ids)
            masks.append(mask)
            s_labels.append(s_label)
            e_labels.append(e_label)

        ids = pad_sequence(ids, batch_first=True)
        masks = pad_sequence(masks, batch_first=True)
        s_labels = pad_sequence(s_labels, batch_first=True)
        e_labels = pad_sequence(e_labels, batch_first=True)
        return ids, masks, s_labels, e_labels

    # -------- Track training loss --------
    epoch_losses = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        atse_loader = DataLoader(train_atse, batch_size=4, shuffle=True, collate_fn=lambda x: x)
        owse_loader = DataLoader(train_owse, batch_size=4, shuffle=True, collate_fn=lambda x: x)

        atse_iter = iter(atse_loader)
        owse_iter = iter(owse_loader)

        for step in range(max(len(atse_loader), len(owse_loader))):
            optimizer.zero_grad()

            try:
                batch = next(atse_iter)
                ids, masks, s_labels, e_labels = encode_texts(batch, "atse")
                ids, masks, s_labels, e_labels = ids.to(device), masks.to(device), s_labels.to(device), e_labels.to(device)
                s_pred, e_pred = model(ids, masks)
                loss_atse = bce(s_pred, s_labels) + bce(e_pred, e_labels)
            except StopIteration:
                loss_atse = 0

            try:
                batch = next(owse_iter)
                ids, masks, s_labels, e_labels = encode_texts(batch, "owse")
                ids, masks, s_labels, e_labels = ids.to(device), masks.to(device), s_labels.to(device), e_labels.to(device)
                s_pred, e_pred = model(ids, masks)
                loss_owse = bce(s_pred, s_labels) + bce(e_pred, e_labels)
            except StopIteration:
                loss_owse = 0

            if isinstance(loss_atse, int):
                loss = loss_owse
            elif isinstance(loss_owse, int):
                loss = loss_atse
            else:
                loss = λ * loss_atse + (1 - λ) * loss_owse

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / (len(atse_loader) + len(owse_loader))
        epoch_losses.append(avg_loss)
        print(f" Epoch {epoch}: Joint Loss = {avg_loss:.4f}")

    print(" Training Completed!\n")

    # --- Save training loss for visualization ---
    with open("training_loss.json", "w") as f:
        json.dump({"epochs": list(range(1, epochs + 1)), "loss": epoch_losses}, f, indent=4)
    print("[INFO] Training loss saved to training_loss.json ✅")

# ====================================================
# Aspect–Opinion Extraction 
# ====================================================

def extract_pairs(model, tokenizer, text, device=None, threshold=0.6):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval()
    pairs = []

    def clean_text(t):
        t = re.sub(r"[^a-zA-Z\s]", "", t)
        t = re.sub(r"\b(was|is|are|were|the|a|an|and|but|very)\b", "", t)
        return t.strip()

    enc = tokenizer(text, return_offsets_mapping=True, truncation=True, max_length=128)
    ids = torch.tensor([enc["input_ids"]]).to(device)
    mask = torch.tensor([enc["attention_mask"]]).to(device)

    with torch.no_grad():
        s_log, e_log = model(ids, mask)
        s_prob = torch.sigmoid(s_log).cpu().numpy()[0]
        e_prob = torch.sigmoid(e_log).cpu().numpy()[0]

    offsets = enc["offset_mapping"]
    tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"])
    aspects = []
    for i, s in enumerate(s_prob):
        if s > threshold:
            for j in range(i, len(e_prob)):
                if e_prob[j] > threshold:
                    asp_tokens = tokens[i:j + 1]
                    asp_text = tokenizer.convert_tokens_to_string(asp_tokens).lower()
                    asp_text = clean_text(asp_text)
                    if asp_text and len(asp_text) > 1:
                        aspects.append((asp_text, offsets[i][0], offsets[j][1]))
                    break

    seen_pairs = set()
    for asp, a_s, a_e in aspects:
        question = f"What do you think about the {asp}?"
        enc_qs = tokenizer(question, text, truncation="only_second",
                           return_offsets_mapping=True, max_length=128)
        ids = torch.tensor([enc_qs["input_ids"]]).to(device)
        mask = torch.tensor([enc_qs["attention_mask"]]).to(device)

        with torch.no_grad():
            s_log, e_log = model(ids, mask)
            s_prob = torch.sigmoid(s_log).cpu().numpy()[0]
            e_prob = torch.sigmoid(e_log).cpu().numpy()[0]

        qs_tokens = tokenizer.convert_ids_to_tokens(enc_qs["input_ids"])
        q_offsets = enc_qs["offset_mapping"]
        best_pair, best_score = None, 0.0

        for i, s in enumerate(s_prob):
            if s > threshold:
                for j in range(i, len(e_prob)):
                    if e_prob[j] > threshold:
                        opinion_tokens = qs_tokens[i:j + 1]
                        opinion = tokenizer.convert_tokens_to_string(opinion_tokens).lower()
                        opinion = clean_text(opinion)
                        if not opinion or len(opinion.split()) > 4:
                            continue
                        score = 0.7 * ((s + e_prob[j]) / 2)
                        if score > best_score:
                            best_score = score
                            best_pair = (asp, opinion)
                        break

        if best_pair:
            asp_text, op_text = best_pair
            if not re.search(r"\b(think about|what|do you|about)\b", op_text):
                if best_pair not in seen_pairs:
                    pairs.append(best_pair)
                    seen_pairs.add(best_pair)
                    print(f" → Aspect: {asp_text:10s} | Opinion: {op_text:10s} | Score: {best_score:.3f}")

    return pairs

# ====================================================
# Updated Evaluation (saves results.json)
# ====================================================

def evaluate_qdsl(model, tokenizer, dataset_path, threshold=0.6):
    print("\n[INFO] Starting Evaluation...")
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    correct, total_pred, total_true = 0, 0, 0
    for ex in data:
        gold_pairs = [
            (ex["text"][a_s:a_e].strip().lower(), ex["text"][o_s:o_e].strip().lower())
            for (a_s, a_e), ops in zip(ex["aspects"], ex["opinions"])
            for (o_s, o_e) in ops
        ]
        preds = extract_pairs(model, tokenizer, ex["text"], threshold=threshold)
        total_true += len(gold_pairs)
        total_pred += len(preds)
        correct += sum(1 for p in preds if p in gold_pairs)

    precision = correct / total_pred if total_pred else 0
    recall = correct / total_true if total_true else 0
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    print(f"\n Final Evaluation Summary")
    print(f"Precision: {precision:.2f} | Recall: {recall:.2f} | F1 Score: {f1:.2f}")

    results = {
        "precision": round(precision, 2),
        "recall": round(recall, 2),
        "f1": round(f1, 2)
    }

    with open("results.json", "w") as f:
        json.dump(results, f, indent=4)

    print("\n[INFO] Results saved to results.json ")
    return results

# ====================================================
# Main
# ====================================================

if __name__ == "__main__":
    torch.manual_seed(42)
    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
    dataset = load_dataset("train.json")
    model = QDSLModel()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Using device: {device}")
    train_qdsl(model, tokenizer, dataset, device, epochs=7, lr=5e-5, λ=0.5)

    torch.save(model.state_dict(), "qdsl_model.pt")
    print("\n Model saved as 'qdsl_model.pt'")

    test_text = "The food was great but the service was poor."
    print(f"\n Example Extraction for: {test_text}")
    pairs = extract_pairs(model, tokenizer, test_text)
    print("\n Extracted Aspect–Opinion Pairs:")
    for a, o in pairs:
        print(f" → [{a}] → [{o}]")

    # Run evaluation and save results
    evaluate_qdsl(model, tokenizer, "train.json")
