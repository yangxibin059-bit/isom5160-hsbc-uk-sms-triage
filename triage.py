"""The two transformer pipelines and the policy that routes SMS text."""

from dataclasses import dataclass
from pathlib import Path

from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

MAX_TOKENS = 128
RISK_LABELS = ("a phishing or fraud attempt by SMS", "an SMS without phishing or fraud")
SPAM_LABELS = ("an unsolicited junk or marketing SMS", "a legitimate and wanted SMS")
TASK_LABELS = {"risk": RISK_LABELS, "spam": SPAM_LABELS}
HYPOTHESIS = "This SMS is {}."
MODELS = {
    "MoritzLaurer/xtremedistil-l6-h256-mnli-fever-anli-ling-binary": "7ea7a471b9ce304035457d285bcf78f6317a4343",
    "typeform/distilbert-base-uncased-mnli": "cfa538a0fddbbd978fefe8966c1aeff7ad409c90",
    "cross-encoder/nli-deberta-v3-xsmall": "a150876415327c80daeff35ca6f68f5ed8cf5c24",
}


def load_components(checkpoint: str, local_only: bool = False):
    revision = MODELS.get(checkpoint) if not Path(checkpoint).is_dir() else None
    options = {"revision": revision, "local_files_only": local_only, "token": False}
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, **options)
    tokenizer.model_max_length = MAX_TOKENS
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, use_safetensors=True, **options
    )
    return tokenizer, model


def make_pipeline(model, tokenizer):
    return pipeline("zero-shot-classification", model=model, tokenizer=tokenizer, device=-1)


def scores(classifier, texts: list[str], task: str, batch_size: int = 32) -> list[float]:
    labels = TASK_LABELS[task]
    if not texts:
        return []
    outputs = classifier(
        texts,
        candidate_labels=list(labels),
        hypothesis_template=HYPOTHESIS,
        multi_label=False,
        batch_size=batch_size,
    )
    return [output["scores"][output["labels"].index(labels[0])] for output in outputs]


@dataclass
class SMSTriage:
    risk_pipeline: object
    spam_pipeline: object
    risk_threshold: float
    spam_threshold: float

    def predict(self, texts: list[str]) -> list[dict]:
        risk = scores(self.risk_pipeline, texts, "risk")
        remaining = [i for i, score in enumerate(risk) if score < self.risk_threshold]
        spam = dict(zip(remaining, scores(self.spam_pipeline, [texts[i] for i in remaining], "spam")))
        return [
            {
                "label": (
                    "smishing" if i not in spam else
                    "spam" if spam[i] >= self.spam_threshold else "ham"
                ),
                "risk_score": risk_score,
                "spam_score": spam.get(i),
            }
            for i, risk_score in enumerate(risk)
        ]
