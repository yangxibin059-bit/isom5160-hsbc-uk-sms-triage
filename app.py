"""Streamlit interface for the HSBC UK coursework prototype."""

import json
import os

import streamlit as st
import torch

from checkpoint_files import verified_model
from sms_data import ROOT, normalize_sms
from triage import SMSTriage, load_components, make_pipeline

PUBLIC_MODELS = {
    "models/smishing_nli": "Shawnyxb/hsbc-uk-sms-triage-risk",
    "models/spam_nli": "Shawnyxb/hsbc-uk-sms-triage-junk",
}

ROUTES = {
    "smishing": ("Priority fraud review", "Verify the sender through a known official channel."),
    "spam": ("Junk-message review", "Review the message under the team’s junk-message policy."),
    "ham": ("Routine queue", "Review the original report. Escalate requests for passwords, one-time codes or transfers even in this queue."),
}


@st.cache_resource
def load_triage() -> SMSTriage:
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    configured = []
    thresholds = []
    for file, env in (
        ("training.json", "SMS_RISK_MODEL"),
        ("spam_training.json", "SMS_SPAM_MODEL"),
    ):
        run = json.loads((ROOT / "results" / file).read_text(encoding="utf-8"))
        policy_file = ROOT / "results" / "routing_policy.json"
        if env == "SMS_RISK_MODEL":
            chosen = json.loads(policy_file.read_text(encoding="utf-8"))["chosen"]
            if chosen["local_model"] != run["local_model"]:
                run = json.loads((ROOT / "results/risk_hard_negative_training.json").read_text())
            if chosen["local_model"] != run["local_model"]:
                raise ValueError("Unknown risk checkpoint in the routing policy")
            run["threshold"] = chosen["threshold"]
        local_model = ROOT / run["local_model"]
        repository = os.environ.get(env)
        if not repository and not local_model.is_dir():
            repository = PUBLIC_MODELS.get(run["local_model"])
        model_name = verified_model(local_model, repository, run["files_sha256"])
        tokenizer, model = load_components(model_name, local_only=True)
        configured.append(make_pipeline(model, tokenizer))
        thresholds.append(run["threshold"])
    return SMSTriage(*configured, *thresholds)


def main() -> None:
    st.set_page_config(page_title="SMS triage · HSBC UK case study")
    st.title("SMS triage")
    st.caption("HSBC UK case study · English-language analyst prototype")
    st.write("Paste one English SMS to see which queue should review it. Remove customer identifiers first.")
    with st.form("sms-triage"):
        message = st.text_area(
            "SMS text", max_chars=1200,
            help="Use an example or remove customer details before pasting a message.",
        )
        requested = st.form_submit_button("Review SMS", type="primary")
    if not requested:
        return
    text = normalize_sms(message)
    if not any(character.isalnum() for character in text):
        st.warning("Enter an English text message to review.")
        return
    try:
        with st.spinner("Analyzing the message…"):
            decision = load_triage().predict([text])[0]
    except (OSError, KeyError, ValueError, RuntimeError):
        st.error("The models could not be loaded or run. Check the checkpoint files and try again.")
        return
    route, next_step = ROUTES[decision["label"]]
    st.subheader(route)
    st.write(next_step)
    st.metric("Phishing model score", f'{decision["risk_score"]:.1%}')
    if decision["spam_score"] is not None:
        st.metric("Junk-message model score", f'{decision["spam_score"]:.1%}')
    st.caption("Scores indicate model preference. Use the result to prioritize human review.")
    st.link_button("HSBC UK guidance on suspicious texts",
                   "https://www.hsbc.co.uk/help/security-centre/received-a-text/")


if __name__ == "__main__":
    main()
