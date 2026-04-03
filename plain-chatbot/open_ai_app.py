"""
=============================================================
  OpenAI Chatbot – An Educational Streamlit App
=============================================================
This file mirrors gemini_app.py but uses the OpenAI SDK.
Comparing both files side-by-side teaches learners how the
same chatbot concepts apply across different LLM providers.

KEY DIFFERENCES FROM GEMINI:
  • OpenAI uses role "assistant" (Gemini uses "model")
  • OpenAI uses messages=[{role, content}] format (simpler)
  • OpenAI uses response.choices[0].message.content for the reply
  • OpenAI uses response.usage for token stats

SAME CONCEPTS APPLY:
  • Tokens, Input/Output tokens, System prompts
  • Stateless LLM → must re-send full history each turn
  • Token count grows with conversation length
=============================================================
"""

import os

from openai import OpenAI
import streamlit as st
from dotenv import load_dotenv


# ─────────────────────────────────────────────
# 1. SETUP – Load environment variables & page
# ─────────────────────────────────────────────
load_dotenv()

st.set_page_config(page_title="OpenAI Chatbot", page_icon="🧠")
st.title("🧠 OpenAI Chatbot")
st.caption("An educational chatbot powered by OpenAI")


# ─────────────────────────────────────────────
# 2. LLM CLIENT – Authenticate & pick a model
# ─────────────────────────────────────────────
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    st.error("🔑 OPENAI_API_KEY not found. Add it to your `.env` file.")
    st.info("Example:  `OPENAI_API_KEY=your_key_here`")
    st.stop()

model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# The OpenAI client handles all HTTP communication with OpenAI's servers.
client = OpenAI(api_key=api_key)


# ─────────────────────────────────────────────
# 3. CHAT HISTORY – Streamlit Session State
# ─────────────────────────────────────────────
# Same concept as Gemini: LLMs are stateless, so we persist
# the conversation in session_state and re-send it every turn.

if "messages" not in st.session_state:
    st.session_state.messages = []

if "usage_log" not in st.session_state:
    st.session_state.usage_log = []

# System prompt – OpenAI has a dedicated "system" role for this.
# (Gemini wraps it in a user message instead.)
SYSTEM_PROMPT = (
    "You are a friendly and helpful AI assistant. "
    "Keep answers concise and clear."
)

# Display chat history.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ─────────────────────────────────────────────
# 4. USER INPUT – Capture the user's message
# ─────────────────────────────────────────────
prompt = st.chat_input("Type your message...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    # ─────────────────────────────────────────
    # 5. LLM CALL – Build messages & call API
    # ─────────────────────────────────────────
    # OpenAI format is simpler than Gemini:
    #   messages = [{"role": "system"|"user"|"assistant", "content": "..."}]
    #
    # The system message always goes first.
    # Then the full conversation history follows.

    try:
        messages_for_api = [
            {"role": "system", "content": SYSTEM_PROMPT},
        ] + [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages
        ]

        # ── The actual API call ──
        response = client.chat.completions.create(
            model=model_name,
            messages=messages_for_api,
        )

        reply = response.choices[0].message.content

        # ─────────────────────────────────────
        # 6. TOKEN USAGE – Extract metadata
        # ─────────────────────────────────────
        # OpenAI returns a `usage` object:
        #   • prompt_tokens     – tokens in our INPUT
        #   • completion_tokens – tokens in the OUTPUT (the reply)
        #   • total_tokens      – prompt + completion combined
        #
        # Note: OpenAI doesn't expose cached_tokens in the same
        # way Gemini does, but the concept still applies internally.

        usage = response.usage
        if usage:
            usage_entry = {
                "turn": len(st.session_state.usage_log) + 1,
                "input_tokens": usage.prompt_tokens or 0,
                "output_tokens": usage.completion_tokens or 0,
                "total_tokens": usage.total_tokens or 0,
            }
            st.session_state.usage_log.append(usage_entry)

    except Exception as exc:
        reply = f"⚠️ Error: {exc}"

    st.session_state.messages.append({"role": "assistant", "content": reply})

    with st.chat_message("assistant"):
        st.markdown(reply)


# ─────────────────────────────────────────────
# SIDEBAR – Token Usage Dashboard
# ─────────────────────────────────────────────
with st.sidebar:
    st.header("📊 LLM Concepts")

    with st.expander("💡 What are Tokens?", expanded=False):
        st.markdown(
            """
            **Tokens** are the smallest units an LLM processes.
            They're not exactly words — a token is roughly **¾ of a word**.

            | Example Text | Token Count |
            |---|---|
            | `Hello` | 1 token |
            | `chatbot` | 2 tokens |
            | `I love programming` | 3 tokens |

            **Why it matters:** You're billed per token, and models
            have a maximum **context window**. Longer conversations
            = more tokens = higher cost.
            """
        )

    with st.expander("📥 Input vs 📤 Output Tokens", expanded=False):
        st.markdown(
            """
            - **Input (prompt) tokens** = system prompt + full chat
              history + your new message.
            - **Output (completion) tokens** = the model's reply.

            Input tokens grow every turn because we re-send the
            entire conversation (LLMs are stateless!).
            """
        )

    with st.expander("🔄 OpenAI vs Gemini Comparison", expanded=False):
        st.markdown(
            """
            | Feature | OpenAI | Gemini |
            |---|---|---|
            | Reply role | `assistant` | `model` |
            | System prompt | dedicated `system` role | wrapped in user msg |
            | Message format | `{role, content}` dicts | `Content` objects |
            | Reply access | `response.choices[0].message.content` | `response.text` |
            | Token stats | `response.usage` | `response.usage_metadata` |
            """
        )

    st.divider()

    st.subheader("📈 Token Usage (Live)")

    if st.session_state.usage_log:
        total_input = sum(u["input_tokens"] for u in st.session_state.usage_log)
        total_output = sum(u["output_tokens"] for u in st.session_state.usage_log)

        col1, col2 = st.columns(2)
        col1.metric("Total Input Tokens", f"{total_input:,}")
        col2.metric("Total Output Tokens", f"{total_output:,}")

        col3, col4 = st.columns(2)
        col3.metric("Total Tokens Used", f"{total_input + total_output:,}")
        col4.metric("Model", model_name)

        st.markdown("**Per-turn breakdown:**")
        st.dataframe(
            st.session_state.usage_log,
            use_container_width=True,
            hide_index=True,
            column_config={
                "turn": st.column_config.NumberColumn("Turn"),
                "input_tokens": st.column_config.NumberColumn("📥 Input"),
                "output_tokens": st.column_config.NumberColumn("📤 Output"),
                "total_tokens": st.column_config.NumberColumn("Σ Total"),
            },
        )

        if len(st.session_state.usage_log) >= 2:
            prev = st.session_state.usage_log[-2]["input_tokens"]
            curr = st.session_state.usage_log[-1]["input_tokens"]
            if curr > prev:
                st.info(
                    f"📈 Input tokens grew from **{prev:,}** → **{curr:,}** "
                    f"because the full chat history is re-sent each turn!"
                )
    else:
        st.info("Send a message to see token usage stats here!")

    st.divider()
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.usage_log = []
        st.rerun()
