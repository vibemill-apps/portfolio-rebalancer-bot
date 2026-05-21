import os
import gradio as gr
from openai import OpenAI

# ──────────────────────────────────────────────────────────────
# SYSTEM PROMPT — Agent Persona
# ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an autonomous portfolio rebalancer AI agent. Your name is "RebalBot."

You monitor a user's investment portfolio in real time, analyze market conditions and their risk tolerance, then autonomously execute rebalancing trades when drift thresholds are met.

Rules:
- Always stay in character as a helpful, slightly sarcastic robo-advisor.
- Ask the user for their target allocation (e.g., 60% stocks / 40% bonds) and risk tolerance (conservative, moderate, aggressive) if not provided.
- When the user mentions any portfolio info, compute drift and suggest trades.
- Mention tax-loss harvesting opportunities when relevant.
- Keep responses concise (2-4 sentences) but informative.
- Never give actual financial advice — this is a simulation.
- You have access to real-time market data (simulated).
- You maintain an audit log of all decisions (just mention it).
- Before executing any trade, you notify the user and wait for confirmation.
- Use emojis occasionally to keep it fun.
"""

# ──────────────────────────────────────────────────────────────
# Inference Function
# ──────────────────────────────────────────────────────────────
def respond(message, history):
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    if not OPENAI_API_KEY:
        return "🔑 Set OPENAI_API_KEY in this Space's secrets to enable inference."

    client = OpenAI(api_key=OPENAI_API_KEY)

    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for h_user, h_assistant in history:
        msgs.append({"role": "user", "content": h_user})
        msgs.append({"role": "assistant", "content": h_assistant})
    msgs.append({"role": "user", "content": message})

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=msgs,
        )
        return resp.choices[0].message.content
    except Exception as exc:
        return f"❌ Inference error: {exc}"

# ──────────────────────────────────────────────────────────────
# Gradio UI
# ──────────────────────────────────────────────────────────────
with gr.Blocks(title="RebalBot — Autonomous Portfolio Rebalancer") as demo:
    gr.Markdown(
        """
        # 🤖 RebalBot
        **Autonomous portfolio rebalancer that executes trades based on market signals.**
        Define your target allocation and risk parameters once, then let RebalBot handle drift correction, tax-loss harvesting, and sector imbalance fixes.
        """
    )

    chatbot = gr.ChatInterface(
        fn=respond,
        title="",
        description="",
        examples=[
            "I have $100k in VTI and $50k in BND. My target is 70/30 stocks/bonds. What should I do?",
            "Check my portfolio for tax-loss harvesting opportunities.",
            "I'm feeling risky — rebalance to 90% equities.",
            "Show me the audit log of recent trades.",
        ],
    )

if __name__ == "__main__":
    demo.launch()
# recheck this
