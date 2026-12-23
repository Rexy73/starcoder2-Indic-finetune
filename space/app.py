"""
Coding assistant for Hindi, Kannada and Tamil: StarCoder2-3B + the fine-tuned LoRA adapter.

Runs in two places:
  * Hugging Face Space on ZeroGPU (free GPU, permanent link)
  * Kaggle / Colab notebook with a temporary public share link

Config through environment variables (all optional):
  ADAPTER     Hub repo id ("Rexy73/starcoder2-indic-adapter") or a local folder with adapter_config.json
  BASE_MODEL  default bigcode/starcoder2-3b
  HF_TOKEN    only needed if the adapter repo is private
"""
import os

import gradio as gr
import torch
import transformers
from packaging import version
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------- config
BASE_MODEL = os.environ.get("BASE_MODEL", "bigcode/starcoder2-3b")
ADAPTER = os.environ.get("ADAPTER", "Rexy73/starcoder2-indic-adapter")
HF_TOKEN = os.environ.get("HF_TOKEN") or None
MAX_NEW_TOKENS = 512          # Kannada / Tamil text uses many tokens, so leave room for explanation + code
MAX_TURNS_SHOWN = 8
IS_SPACE = "SPACE_ID" in os.environ

# ZeroGPU gives a GPU only inside functions decorated with @spaces.GPU.
# Everywhere else the decorator is a no-op.
try:
    import spaces
    gpu = spaces.GPU(duration=45)
except Exception:
    def gpu(fn):
        return fn

# ---------------------------------------------------------------- model
DEVICE = "cuda" if (IS_SPACE or torch.cuda.is_available()) else "cpu"
if DEVICE == "cuda" and (IS_SPACE or torch.cuda.get_device_capability(0)[0] >= 8):
    DTYPE = torch.bfloat16
elif DEVICE == "cuda":
    DTYPE = torch.float16          # T4 / P100 have no native bf16
else:
    DTYPE = torch.float32
DT_KEY = "dtype" if version.parse(transformers.__version__) >= version.parse("4.56") else "torch_dtype"

print(f"Loading {BASE_MODEL} + adapter {ADAPTER} on {DEVICE} ({DTYPE}) ...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, **{DT_KEY: DTYPE})
model = PeftModel.from_pretrained(base, ADAPTER, token=HF_TOKEN)
model.to(DEVICE).eval()
print("Ready.")


# ---------------------------------------------------------------- generation
def build_prompt(instruction: str) -> str:
    return f"### Instruction:\n{instruction}\n\n### Response:\n"


@gpu
def generate_reply(question: str) -> str:
    enc = tokenizer(build_prompt(question), return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                             repetition_penalty=1.05, pad_token_id=tokenizer.eos_token_id)
    text = tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
    text = text.split("### Instruction")[0].strip()
    if text.count("```") % 2:                      # close a code block that was cut off
        text += "\n```"
    return text or "*(empty reply, please rephrase the question)*"


# ---------------------------------------------------------------- chat logic (no GPU needed here)
def render(history):
    if not history:
        return "*Ask a coding question in Hindi, Kannada or Tamil, then press Send.*"
    blocks = []
    for question, answer in history[-MAX_TURNS_SHOWN:]:
        quoted = "\n".join("> " + line for line in question.splitlines())
        blocks.append(f"**You**\n\n{quoted}\n\n**Assistant**\n\n{answer}")
    return "\n\n---\n\n".join(blocks)


def chat(message, history):
    message = (message or "").strip()
    if not message:
        return history, render(history), ""
    reply = generate_reply(message)
    history = history + [(message, reply)]
    return history, render(history), ""


# ---------------------------------------------------------------- UI
EXAMPLES = [
    ["दो संख्याओं का योग निकालने वाला Python फ़ंक्शन लिखो।"],
    ["ಒಂದು ಪಟ್ಟಿಯಲ್ಲಿರುವ ಸಂಖ್ಯೆಗಳನ್ನು ಕ್ರಮವಾಗಿ ಜೋಡಿಸುವ Python ಫಂಕ್ಷನ್ ಬರೆಯಿರಿ."],
    ["ஒரு சரத்தை (string) தலைகீழாக மாற்றும் Python செயல்பாட்டை எழுதுங்கள்."],
    ["300px की चौड़ाई और 200px की ऊंचाई वाला टेक्स्ट एरिया बनाने के लिए CSS का उपयोग करें।"],
    ["$100 ಕ್ಕಿಂತ ಹೆಚ್ಚು ಬೆಲೆ ಇರುವ 'Product' ಟೇಬಲ್‌ನ ಎಲ್ಲಾ ಉತ್ಪನ್ನಗಳ ಹೆಸರುಗಳನ್ನು ಪಡೆಯಲು SQL ಕ್ಯುರಿ ಬರೆಯಿರಿ."],
    ["கொடுக்கப்பட்ட எண் இரட்டைப்படை எண்ணா (even) அல்லது ஒற்றைப்படை எண்ணா (odd) என்பதைக் கண்டறியும் ஒரு பங்க்ஷனை எழுதவும்."],
]

with gr.Blocks(title="Coding assistant in Hindi, Kannada and Tamil") as demo:
    gr.Markdown(
        "# Coding assistant in Hindi, Kannada and Tamil\n"
        "A fine-tuned StarCoder2-3B that explains and writes code in the language you ask in.\n\n"
        "*Each question is answered on its own, with no memory of earlier messages. "
        "Explanations can be inaccurate, so always check the code.*"
    )
    state = gr.State([])
    log = gr.Markdown(render([]))
    box = gr.Textbox(label="Your question (Hindi / Kannada / Tamil)", lines=3)
    with gr.Row():
        send_btn = gr.Button("Send", variant="primary")
        clear_btn = gr.Button("Clear")
    gr.Examples(examples=EXAMPLES, inputs=[box], label="Try an example")

    send_btn.click(chat, inputs=[box, state], outputs=[state, log, box])
    box.submit(chat, inputs=[box, state], outputs=[state, log, box])
    clear_btn.click(lambda: ([], render([]), ""), inputs=None, outputs=[state, log, box])

if __name__ == "__main__":
    share = (not IS_SPACE) and os.environ.get("SHARE", "1") == "1"
    demo.queue().launch(share=share)
