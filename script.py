import os
import json
import datetime
import streamlit as st
from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

from prompt_templates import (
    SYSTEM_PROMPT,
    PRELEARNING_PROMPT,
    SCRIPT_GENERATION,
    VALIDATION_PROMPT,
    GENERATE_PHRASES_PROMPT,
    GENERATE_SITUATION_PROMPT,
)

load_dotenv()

OPENAI_API_KEY = st.secrets.get("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")


# ─── LLM helpers ─────────────────────────────────────────────────────────────

def generate_situation(topic: str, level: str) -> str:
    llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.8)
    prompt = ChatPromptTemplate.from_messages([
        ("system", GENERATE_SITUATION_PROMPT),
        ("user", "Generate the situation now.")
    ])
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"topic": topic, "level": level}).strip()


def generate_phrases_from_situation(situation: str, level: str) -> str:
    llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.7)
    prompt = ChatPromptTemplate.from_messages([
        ("system", GENERATE_PHRASES_PROMPT),
        ("user", "Generate the phrases now.")
    ])
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"situation": situation, "level": level}).strip()


def generate_prelearning(cfg):
    llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.3)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("system", PRELEARNING_PROMPT),
        ("user", "{text}")
    ])
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"text": cfg["prelearning_words"]})


def generate_script(cfg):
    llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.2)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("user", SCRIPT_GENERATION)
    ])
    chain = prompt | llm | StrOutputParser()
    return chain.invoke(cfg)


def validate_script(script, cfg):
    llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0.1)
    prompt = ChatPromptTemplate.from_messages([
        ("system", VALIDATION_PROMPT),
        ("user", "{script}")
    ])
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"script": script, **cfg})


def update_scenario_with_user_input(user_input):
    llm = ChatOpenAI(model="gpt-4.1-mini")
    scenario = st.session_state.scenario
    cfg = scenario["config"]
    current_script = scenario["script"]

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("system", SCRIPT_GENERATION),
        ("system", """
            You are an interactive scenario editor.
            You must:
            - Understand the user's request
            - Decide whether user wants: explanation, partial rewrite, full regeneration
            - NEVER break constraints
            - ONLY modify requested parts
        """),
        ("user", """
            CURRENT SCRIPT:
            {script}

            USER MESSAGE:
            {user_input}

            CONFIG:
            Situation: {situation}
            Level: {level}
            Single response: {total_open_responses}
            MCQ: {total_mcq}
            Yes/No: {total_yes_no}

            Respond with updated script + explanation
        """)
    ])
    chain = prompt | llm | StrOutputParser()
    updated_script = chain.invoke({"script": current_script, "user_input": user_input, **cfg})

    st.session_state.scenario["script"] = updated_script
    st.session_state.messages.append({"role": "assistant", "content": updated_script})


# ─── State ───────────────────────────────────────────────────────────────────

def init_state():
    defaults = {
        "messages": [],
        "config": None,
        "scenario": None,
        "generated": False,
        "phrases_mode": "manual",
        "ai_phrases": "",
        "phrases_gen_count": 0,
        "situation_mode": "manual",
        "ai_situation": "",
        "situation_gen_count": 0,
        "scenario_log": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ─── Log helpers ─────────────────────────────────────────────────────────────

def log_scenario(cfg: dict, script: str):
    entry = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "config": {k: v for k, v in cfg.items() if k != "prelearning_script"},
        "prelearning_script": cfg.get("prelearning_script", ""),
        "script": script,
    }
    st.session_state.scenario_log.append(entry)


def build_log_text() -> str:
    lines = []
    for i, entry in enumerate(st.session_state.scenario_log, 1):
        cfg = entry["config"]
        lines.append("=" * 70)
        lines.append(f"SCENARIO #{i}  —  {entry['timestamp']}")
        lines.append("=" * 70)
        lines.append(f"Situation : {cfg.get('situation', '')}")
        lines.append(f"Level     : {cfg.get('level', '')}")
        lines.append(f"Phrases   : {cfg.get('prelearning_words', '')}")
        lines.append(f"MCQ       : {cfg.get('total_mcq', 0)}")
        lines.append(f"Yes/No    : {cfg.get('total_yes_no', 0)}")
        lines.append(f"Open      : {cfg.get('total_open_responses', 0)}")
        lines.append("")
        lines.append("── Pre-learning ──")
        lines.append(entry.get("prelearning_script", ""))
        lines.append("")
        lines.append("── Script ──")
        lines.append(entry["script"])
        lines.append("")
    return "\n".join(lines)


# ─── Generation ──────────────────────────────────────────────────────────────

def run_generation():
    cfg = st.session_state.config

    prelearning_result = generate_prelearning(cfg)
    print("Prelearning done")
    st.session_state.messages.append({"role": "assistant", "content": prelearning_result})
    cfg = {**cfg, "prelearning_script": prelearning_result}

    raw_script = generate_script(cfg)
    print("Script generation done")
    st.session_state.messages.append({"role": "assistant", "content": raw_script})

    validated_script = validate_script(raw_script, cfg)
    print("Script validation done")

    st.session_state.scenario = {"script": validated_script, "config": cfg}
    st.session_state.messages.append({"role": "assistant", "content": validated_script})
    st.session_state.generated = True

    log_scenario(cfg, validated_script)


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    st.title("Script Generator")
    init_state()

    st.sidebar.header("Setup")

    # ── Level (one selector for everything) ──────────────────────────────────
    level = st.sidebar.selectbox("English Level", ["Beginner", "Intermediate", "Advanced"])

    # ── Quick Generate ────────────────────────────────────────────────────────
    st.sidebar.divider()
    st.sidebar.subheader("⚡ Quick Generate")
    st.sidebar.caption(
        "One click — AI auto-generates the situation, phrases, and a full script "
        "with **3 MCQ + 3 Yes/No + 3 Open Response** questions. "
        "Optionally enter a topic below, or leave blank for a random one."
    )
    quick_topic = st.sidebar.text_input(
        "Topic (optional)",
        placeholder="e.g. 'renting a flat', 'pharmacy visit' — or leave blank",
        key="quick_topic",
    )
    if st.sidebar.button("⚡ Quick Generate Everything", use_container_width=True, type="primary"):
        with st.spinner("Auto-generating everything… ⏳"):
            auto_situation = generate_situation(quick_topic.strip(), level)
            st.session_state.ai_situation = auto_situation
            st.session_state.situation_gen_count += 1

            auto_phrases = generate_phrases_from_situation(auto_situation, level)
            st.session_state.ai_phrases = auto_phrases
            st.session_state.phrases_gen_count += 1

            st.session_state.config = {
                "situation": auto_situation,
                "prelearning_words": auto_phrases,
                "total_mcq": 3,
                "total_yes_no": 3,
                "total_open_responses": 3,
                "level": level,
            }
            st.session_state.messages = []
            run_generation()

    # ── Manual Setup ──────────────────────────────────────────────────────────
    st.sidebar.divider()
    st.sidebar.subheader("Manual Setup")

    # Situation
    sit_mode = st.sidebar.radio(
        "Situation",
        options=["Enter manually", "Generate with AI"],
        index=0 if st.session_state.situation_mode == "manual" else 1,
        horizontal=True,
        key="sit_mode_radio",
    )
    st.session_state.situation_mode = "manual" if sit_mode == "Enter manually" else "ai"

    if st.session_state.situation_mode == "manual":
        situation = st.sidebar.text_input("Situation text", key="situation_manual")
    else:
        topic = st.sidebar.text_input(
            "Topic / theme (e.g. 'job interview', 'hotel check-in')",
            placeholder="Optional — leave blank for a random topic",
            key="situation_topic",
        )
        if not topic.strip():
            st.sidebar.caption("💡 No topic entered — AI will pick a random everyday English situation.")

        if st.sidebar.button("🔄 Generate Situation", use_container_width=True, key="gen_sit_btn"):
            with st.sidebar.status("Generating situation…", expanded=False):
                st.session_state.ai_situation = generate_situation(topic.strip(), level)
                st.session_state.situation_gen_count += 1

        situation = st.sidebar.text_area(
            "Generated Situation (editable)",
            value=st.session_state.ai_situation,
            placeholder="Situation will appear here after generation…",
            height=100,
            key=f"ai_sit_editor_{st.session_state.situation_gen_count}",
        )
        st.session_state.ai_situation = situation

    # Question counts
    num_mcq = st.sidebar.number_input("Number of Multiple Choice Questions", min_value=0, step=1)
    num_yes_no = st.sidebar.number_input("Number of Yes/No Questions", min_value=0, step=1)
    num_open_responses = st.sidebar.number_input("Number of Single Response Questions", min_value=0, step=1)

    # Pre-Learning Phrases
    st.sidebar.markdown("**Pre-Learning Phrases**")
    phrases_mode = st.sidebar.radio(
        "Phrases source",
        options=["Enter manually", "Generate with AI"],
        index=0 if st.session_state.phrases_mode == "manual" else 1,
        horizontal=True,
    )
    st.session_state.phrases_mode = "manual" if phrases_mode == "Enter manually" else "ai"

    if st.session_state.phrases_mode == "manual":
        manual_phrases = st.sidebar.text_area(
            "Pre-Learning Words / Phrases",
            placeholder="One phrase per line…",
            height=140,
        )
    else:
        manual_phrases = ""

        if st.sidebar.button(
            "🔄 Generate Phrases",
            disabled=not situation.strip(),
            use_container_width=True,
        ):
            with st.sidebar.status("Generating…", expanded=False):
                st.session_state.ai_phrases = generate_phrases_from_situation(situation, level)
                st.session_state.phrases_gen_count += 1

        if not situation.strip():
            st.sidebar.warning("Enter a **Situation** first to generate phrases.")

        edited_phrases = st.sidebar.text_area(
            "Generated Phrases (editable)",
            value=st.session_state.ai_phrases,
            placeholder="Phrases will appear here after generation…",
            height=160,
            key=f"ai_phrases_editor_{st.session_state.phrases_gen_count}",
        )
        st.session_state.ai_phrases = edited_phrases

    final_phrases = (
        manual_phrases.strip()
        if st.session_state.phrases_mode == "manual"
        else st.session_state.ai_phrases.strip()
    )

    submit_disabled = not final_phrases or not situation.strip()
    if submit_disabled:
        st.sidebar.info("Fill in **Situation** and **Phrases** to proceed.")

    if st.sidebar.button("Submit", disabled=submit_disabled, use_container_width=True):
        st.session_state.config = {
            "situation": situation,
            "prelearning_words": final_phrases,
            "total_mcq": num_mcq,
            "total_yes_no": num_yes_no,
            "total_open_responses": num_open_responses,
            "level": level,
        }
        st.session_state.messages = []
        with st.spinner("Generating script… This may take a moment ⏳"):
            run_generation()

    # ── Scenario Log ──────────────────────────────────────────────────────────
    if st.session_state.scenario_log:
        st.sidebar.divider()
        st.sidebar.subheader(f"📋 Scenario Log ({len(st.session_state.scenario_log)})")

        log_text = build_log_text()
        st.sidebar.download_button(
            label="⬇️ Download All Scenarios (.txt)",
            data=log_text,
            file_name=f"scenario_log_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
            use_container_width=True,
        )

        with st.sidebar.expander("View log entries"):
            for i, entry in enumerate(reversed(st.session_state.scenario_log), 1):
                cfg = entry["config"]
                st.markdown(
                    f"**#{len(st.session_state.scenario_log) - i + 1}** · {entry['timestamp']}  \n"
                    f"_{cfg.get('situation', '')}_ · {cfg.get('level', '')}"
                )

    # ── Chat ──────────────────────────────────────────────────────────────────
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_input := st.chat_input("Type your response here"):
        st.session_state.messages.append({"role": "user", "content": user_input})
        if st.session_state.scenario:
            update_scenario_with_user_input(user_input)


if __name__ == "__main__":
    main()