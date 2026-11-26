"""Launch: .venv/bin/python -m streamlit run streamlit_app.py"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

# Demo inference uses only saved checkpoints and the frozen local retrieval index.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import streamlit as st
import torch

from src.multiconer_ner.demo import (
    A5Engine, EXAMPLES, LANGUAGES, conll_output, discover_profiles, highlighted_html,
)

ROOT = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)

st.set_page_config(page_title="A5 · MultiCoNER Live", page_icon="🔎", layout="wide")


@st.cache_resource
def get_engine():
    # Shared across reruns and visitors; the engine serializes all model/KB access.
    return A5Engine(ROOT)


def load_example():
    st.session_state["input_text"] = EXAMPLES[st.session_state["language"]]
    st.session_state.pop("result", None)


def show_result(result):
    st.divider()
    st.subheader("What A5 found")
    st.caption(f"{LANGUAGES[result['language']]} · {result['profile_name']} · {result['device'].upper()}")
    metrics = st.columns(4)
    metrics[0].metric("Entities", len(result["entities"]))
    metrics[1].metric("Entity types", len({e["type"] for e in result["entities"]}))
    metrics[2].metric("Input tokens", len(result["tokens"]))
    metrics[3].metric("Inference time", f"{result['inference_seconds']:.2f} s")
    st.caption(f"End-to-end: {result['elapsed_seconds']:.2f} s, including retrieval and any first model load.")

    overview, token_tab, retrieval_tab, ensemble_tab = st.tabs([
        "Highlighted entities", "Token predictions", "Retrieval context", "Ensemble details",
    ])
    with overview:
        with st.container(border=True):
            st.markdown(highlighted_html(result["text"], result["entities"]), unsafe_allow_html=True)
        if result["entities"]:
            st.dataframe([{"Entity": e["text"], "Fine-grained type": e["type"],
                           "Start character": e["start_char"], "End character (exclusive)": e["end_char_exclusive"]}
                          for e in result["entities"]], hide_index=True, width="stretch")
        else:
            st.info("A5 did not identify any entities in this passage. Try another sentence.")
        st.caption("Predicted entity types are the model's fine-grained MultiCoNER labels.")
    with token_tab:
        st.caption("B begins an entity, I continues it, and O marks a token outside an entity.")
        st.dataframe([{"Position": i, "Token": token, "BIO tag": tag, "Raw BIO tag": raw}
                      for i, (token, tag, raw) in enumerate(zip(result["tokens"], result["predicted_bio"], result["raw_predicted_bio"]))],
                     hide_index=True, width="stretch")
        if result["bio_repair_applied"]:
            st.info("Invalid BIO continuations were promoted to B tags for the highlighted spans. Raw predictions are retained.")
    with retrieval_tab:
        st.write("The offline BM25 index supplies context in the selected language. Saved score and entry limits filter the hits before gated fusion.")
        if result["retrieval_hits"]:
            st.dataframe(result["retrieval_hits"], hide_index=True, width="stretch")
            st.caption("passed_filter indicates the score/entry filter; the context budget may shorten or remove later entries.")
        else:
            st.info("No retrieval hits were used for this input.")
        st.write("Context retained by the tokenizer")
        st.text(result["retained_context"] or "No context retained; the model used the sentence alone.")
        st.caption(f"{result['context_subword_count']} context subwords · {result['subword_count']} total encoded subwords")
    with ensemble_tab:
        st.write(result["decoding"] + ".")
        st.write("All three checkpoints run on the same encoded input. Their predictions below are decoded independently for comparison.")
        rows = []
        for i, token in enumerate(result["tokens"]):
            rows.append({"Token": token, **{f"Member {j + 1}": m["predicted_bio"][i] for j, m in enumerate(result["members"])},
                         "A5 ensemble": result["raw_predicted_bio"][i]})
        st.dataframe(rows, hide_index=True, width="stretch")
        with st.expander("Checkpoint paths and saved input settings"):
            for member in result["members"]:
                st.code(member["checkpoint"], language=None)
            st.json(result["input_config"])
        st.caption("Noise augmentation and auxiliary training losses are disabled during inference.")
    downloads = st.columns(2)
    downloads[0].download_button("Download predictions · JSON", json.dumps(result, ensure_ascii=False, indent=2),
                                 "a5_prediction.json", "application/json", width="stretch")
    downloads[1].download_button("Download BIO tags · CoNLL", conll_output(result),
                                 "a5_prediction.conll", "text/plain; charset=utf-8", width="stretch")


def main():
    st.markdown("**MULTICONER II / LIVE INFERENCE**")
    st.title("Meet the entities in your text.")
    st.write("Explore A5, our three-member ensemble for fine-grained multilingual named entity recognition.")
    try:
        profiles = discover_profiles(ROOT)
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Could not read the saved A5 configuration: {exc}")
        return
    if not profiles:
        st.error("No complete A5 ensemble found. Place all three saved seed checkpoints under models/<ensemble>_seed1/best_model, seed2/best_model and seed3/best_model.")
        return
    engine = get_engine()
    with st.sidebar:
        st.title("A5 demo")
        st.caption("Saved checkpoints · Local inference")
        profile_index = st.selectbox("Model ensemble", range(len(profiles)), format_func=lambda i: profiles[i]["label"], key="profile_index")
        profile = profiles[profile_index]
        device_choice = st.selectbox("Compute device", ["Automatic", "CPU"] + (["CUDA"] if torch.cuda.is_available() else []))
        device = "cuda" if device_choice == "CUDA" or (device_choice == "Automatic" and torch.cuda.is_available()) else "cpu"
        st.caption(f"Using {device.upper()}. Models are kept in memory after the first load.")
        if device == "cpu":
            st.caption("The large ensemble needs several GB of RAM. The first load takes longer than later predictions.")
        if st.button("Load A5 model", width="stretch"):
            try:
                with st.spinner("Loading three checkpoints and the frozen retrieval index…"):
                    engine.load(profile["paths"], device)
            except Exception as exc:
                logger.exception("A5 loading failed")
                st.error(f"Could not load A5: {exc}")
        ready = engine.is_loaded(profile["paths"], device)
        model_status = st.empty()
        model_status.success("Model loaded") if ready else model_status.info("Ready to load on first inference")
        st.divider()
        st.write("**From sentence to entities**")
        st.write("Language-specific retrieval → context filtering → XLM-R with gated fusion → averaged emissions and CRF scores → entity spans")
        st.caption("Live inputs have no gold annotations, so this demo reports predictions and runtime.")

    if st.session_state.get("language") not in profile["languages"]:
        st.session_state["language"] = profile["languages"][0]
        load_example()
    language_col, example_col = st.columns([3, 1], vertical_alignment="bottom")
    language_col.selectbox("Input language", profile["languages"], format_func=lambda code: LANGUAGES.get(code, code), key="language")
    example_col.button("Use example", on_click=load_example, width="stretch")
    mode_label = st.radio("Tokenization", ["Natural text", "Whitespace tokens"], horizontal=True,
                          help="Natural text separates punctuation and Chinese characters. Whitespace tokens preserves dataset-style input exactly; separate punctuation with spaces.")
    mode = "natural" if mode_label == "Natural text" else "whitespace"
    with st.form("inference_form"):
        st.text_area("Your sentence", key="input_text", height=145, max_chars=10000,
                     help="Use one sentence or a short passage. The checkpoint's 256-subword limit also includes special tokens; context is reduced first.")
        submitted = st.form_submit_button("Run A5 inference", type="primary", width="stretch")
    st.caption("Choose the language of your input. Examples are editable, and every run computes fresh predictions.")
    if submitted:
        st.session_state.pop("result", None)
        try:
            with st.spinner("Running retrieval and all three A5 members…"):
                result = engine.predict(st.session_state["input_text"], st.session_state["language"], profile["paths"], device, mode)
            result["profile_name"] = profile["name"]
            st.session_state["result"] = result
            model_status.success("Model loaded")
        except ValueError as exc:
            st.error(str(exc))
        except (OSError, RuntimeError, ImportError) as exc:
            logger.exception("A5 inference failed")
            st.error(str(exc))
        except Exception:
            logger.exception("Unexpected A5 inference error")
            st.error("Inference failed. Check the server log for details.")
    result = st.session_state.get("result")
    if result:
        if (result["text"], result["language"], result["profile_name"], result["device"], result["tokenization"]) != (
                st.session_state["input_text"], st.session_state["language"], profile["name"], device, mode):
            st.info("The result below belongs to the previous input/settings. Run inference to update it.")
        show_result(result)
    else:
        st.info("Load an example or enter your own text, then run A5 to see the predicted entities.")


if __name__ == "__main__":
    main()
