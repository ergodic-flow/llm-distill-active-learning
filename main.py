import math
import random
import re
from collections import Counter

from datasets import load_dataset
from openai import OpenAI
import matplotlib.pyplot as plt

SEED = 42
INITIAL_PER_CLASS = 50
SAMPLES_PER_ROUND = 10
N_ROUNDS = 60
LLM_BASE_URL = "http://localhost:8080/v1"
LLM_MODEL = "default"
TEST_SIZE = 5000


class MultinomialNB:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.classes = []
        self._class_log_prior = {}
        self._log_prob = {}
        self._unk = {}

    @staticmethod
    def _tokenize(text):
        return re.findall(r"[a-z]+", text.lower())

    def fit(self, texts, labels):
        self.classes = sorted(set(labels))
        n_total = len(labels)

        class_count = Counter(labels)
        self._class_log_prior = {
            c: math.log(cnt / n_total) for c, cnt in class_count.items()
        }

        wc = {c: Counter() for c in self.classes}
        vocab = set()
        for text, label in zip(texts, labels):
            tokens = self._tokenize(text)
            wc[label].update(tokens)
            vocab.update(tokens)

        v = len(vocab)
        self._log_prob = {}
        self._unk = {}
        for c in self.classes:
            total = sum(wc[c].values())
            denom = total + self.alpha * v
            self._log_prob[c] = {
                w: math.log((cnt + self.alpha) / denom)
                for w, cnt in wc[c].items()
            }
            self._unk[c] = math.log(self.alpha / denom)
        return self

    def _scores(self, text):
        tokens = self._tokenize(text)
        out = []
        for c in self.classes:
            lp = self._class_log_prior[c]
            cp = self._log_prob[c]
            unk = self._unk[c]
            for t in tokens:
                lp += cp.get(t, unk)
            out.append(lp)
        return out

    def predict_proba(self, texts):
        results = []
        for text in texts:
            scores = self._scores(text)
            mx = max(scores)
            log_norm = mx + math.log(sum(math.exp(s - mx) for s in scores))
            results.append([math.exp(s - log_norm) for s in scores])
        return results

    def predict(self, texts):
        results = []
        for text in texts:
            scores = self._scores(text)
            best_i = 0
            for i in range(1, len(scores)):
                if scores[i] > scores[best_i]:
                    best_i = i
            results.append(self.classes[best_i])
        return results


def accuracy(y_true, y_pred):
    return sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)


def load_data():
    ds = load_dataset("stanfordnlp/imdb")
    return ds["train"], ds["test"]


def stratified_subsample(dataset, n, seed):
    rng = random.Random(seed)
    pos = [i for i in range(len(dataset)) if dataset[i]["label"] == 1]
    neg = [i for i in range(len(dataset)) if dataset[i]["label"] == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    half = n // 2
    indices = pos[:half] + neg[:half]
    rng.shuffle(indices)
    return dataset.select(indices)


def split_initial_pool(labels, n_per_class, seed):
    rng = random.Random(seed)
    pos = [i for i, l in enumerate(labels) if l == 1]
    neg = [i for i, l in enumerate(labels) if l == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    pool = pos[:n_per_class] + neg[:n_per_class]
    remaining = pos[n_per_class:] + neg[n_per_class:]
    rng.shuffle(remaining)
    return pool, remaining


def llm_label(texts, client):
    labels = []
    for text in texts:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Classify the following movie review as positive or negative. "
                        "Reply with exactly one word: positive or negative."
                    ),
                },
                {"role": "user", "content": text[:2000]},
            ],
            temperature=0.0,
            max_tokens=10,
        )
        ans = resp.choices[0].message.content.strip().lower()
        if "positive" in ans:
            labels.append(1)
        elif "negative" in ans:
            labels.append(0)
        else:
            labels.append(1)
    return labels


def most_uncertain(probas, n):
    return sorted(range(len(probas)), key=lambda i: abs(probas[i][1] - 0.5))[:n]


def run_random(train, test, pool_idx, remaining_idx):
    rng = random.Random(SEED)
    order = list(remaining_idx)
    rng.shuffle(order)

    idx = list(pool_idx)
    texts = [train[i]["text"] for i in idx]
    labels = [train[i]["label"] for i in idx]

    model = MultinomialNB()
    model.fit(texts, labels)
    acc = accuracy(test["label"], model.predict(test["text"]))
    results = [(len(texts), acc)]

    ptr = 0
    for _ in range(N_ROUNDS):
        batch = order[ptr : ptr + SAMPLES_PER_ROUND]
        if not batch:
            break
        ptr += SAMPLES_PER_ROUND
        idx.extend(batch)
        texts = [train[i]["text"] for i in idx]
        labels = [train[i]["label"] for i in idx]
        model = MultinomialNB()
        model.fit(texts, labels)
        acc = accuracy(test["label"], model.predict(test["text"]))
        results.append((len(texts), acc))
        print(f"  [random] n={len(texts):>4d}  acc={acc:.4f}")

    return results


def run_active(train, test, pool_idx, remaining_idx):
    client = OpenAI(base_url=LLM_BASE_URL, api_key="not-needed")

    texts = [train[i]["text"] for i in pool_idx]
    labels = [train[i]["label"] for i in pool_idx]
    unlabeled = list(remaining_idx)

    model = MultinomialNB()
    model.fit(texts, labels)
    acc = accuracy(test["label"], model.predict(test["text"]))
    results = [(len(texts), acc)]

    for _ in range(N_ROUNDS):
        if not unlabeled:
            break
        n_sel = min(SAMPLES_PER_ROUND, len(unlabeled))

        unlab_texts = [train[i]["text"] for i in unlabeled]
        probas = model.predict_proba(unlab_texts)
        sel_local = most_uncertain(probas, n_sel)

        sel_global = [unlabeled[i] for i in sel_local]
        sel_texts = [train[i]["text"] for i in sel_global]
        llm_labels = llm_label(sel_texts, client)

        texts.extend(sel_texts)
        labels.extend(llm_labels)

        sel_local_set = set(sel_local)
        unlabeled = [v for i, v in enumerate(unlabeled) if i not in sel_local_set]

        model = MultinomialNB()
        model.fit(texts, labels)
        acc = accuracy(test["label"], model.predict(test["text"]))
        results.append((len(texts), acc))
        print(f"  [active] n={len(texts):>4d}  acc={acc:.4f}")

    return results


def plot_results(random_results, active_results, path="results.png"):
    fig, ax = plt.subplots(figsize=(8, 5))
    rx, ry = zip(*random_results)
    ax.plot(rx, ry, "o-", label="Random sampling (ground truth)")
    ax_x, ay = zip(*active_results)
    ax.plot(ax_x, ay, "s--", label="Active learning (LLM labels)")
    ax.set_xlabel("Training samples")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Random Sampling vs Active Learning on IMDB")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\nPlot saved to {path}")


def main():
    print("Loading IMDB dataset...")
    train, test = load_data()
    train_labels = [ex["label"] for ex in train]

    test = stratified_subsample(test, TEST_SIZE, SEED)
    print(f"Test set subsampled to {TEST_SIZE} (balanced) for speed")

    print("Building initial pool (50 pos + 50 neg)...")
    pool_idx, remaining_idx = split_initial_pool(train_labels, INITIAL_PER_CLASS, SEED)

    print(f"\n--- Random Sampling Baseline ({N_ROUNDS} rounds, {SAMPLES_PER_ROUND} samples/round) ---")
    random_results = run_random(train, test, pool_idx, remaining_idx)

    print(
        f"\n--- Active Learning via LLM @ {LLM_BASE_URL} "
        f"({N_ROUNDS} rounds, {SAMPLES_PER_ROUND} samples/round) ---"
    )
    active_results = run_active(train, test, pool_idx, remaining_idx)

    plot_results(random_results, active_results)


if __name__ == "__main__":
    main()
