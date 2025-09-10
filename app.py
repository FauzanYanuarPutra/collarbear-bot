from fastapi import FastAPI, BackgroundTasks
import asyncio
import aiohttp
import ssl
import random
import string
import json
from datetime import datetime
from typing import Dict, List

from transformers import AutoTokenizer, AutoModelForCausalLM

# ====== CONFIG ======
BASE_URL = "https://oid.bti.id:9909"
WS_BASE = "wss://oid.bti.id:8871/websocket"
MSG_URL = f"{BASE_URL}/services/btichat/api/cht-messages"

USERNAME = "ibanbuyer@bti.id"
PASSWORD = "@Bti2023"

MODEL_ID = "IzzulGod/GPT2-Indo-Instruct-Tuned"
MAX_BUBBLE = 600
MAX_BUBBLE_COUNT = 3
HISTORY_PER_CONV = 4

WORKER_COUNT = 5
SEND_SEMAPHORE = 20

ssl_ctx = ssl.create_default_context()
ssl_ctx.check_hostname = False
ssl_ctx.verify_mode = ssl.CERT_NONE

# ====== GLOBALS ======
loop = asyncio.get_event_loop()
http_session: aiohttp.ClientSession = None
xsrf_token: str = None
user_id: str = None
task_queue: asyncio.Queue = asyncio.Queue()
send_sema = asyncio.Semaphore(SEND_SEMAPHORE)
conv_histories: Dict[int, List[Dict[str, str]]] = {}

# ====== Load Hugging Face model ======
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID)

def log(msg: str):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}")

def random_id(length=8):
    return ''.join(random.choices(string.ascii_lowercase + string.digits, k=length))

# ====== FASTAPI ======
app = FastAPI(title="CollarBear Chat Bot HF FastAPI")

@app.on_event("startup")
async def startup_event():
    global http_session
    http_session = aiohttp.ClientSession(cookie_jar=aiohttp.CookieJar())
    log("FastAPI startup complete.")

@app.on_event("shutdown")
async def shutdown_event():
    if http_session and not http_session.closed:
        await http_session.close()
    log("FastAPI shutdown complete.")

@app.get("/")
async def root():
    return {"status": "ok", "msg": "CollarBear Bot ready"}

@app.post("/reply/")
async def reply_endpoint(conv_id: int, user_text: str, background_tasks: BackgroundTasks):
    """
    Endpoint untuk memicu balasan AI
    """
    background_tasks.add_task(generate_ai_reply_partial, user_text, conv_id)
    return {"status": "queued", "conv_id": conv_id, "user_text": user_text}

# ====== AI reply ======
async def generate_ai_reply_partial(user_text: str, conv_id: int):
    hist = conv_histories.get(conv_id, [])[-HISTORY_PER_CONV:]
    conv_block = "".join([f"{'User' if h['role']=='user' else 'Bot'}: {h['content']}\n" for h in hist])
    conv_block += f"User: {user_text}\nBot:"

    inputs = tokenizer(conv_block, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=150)
    reply_text = tokenizer.decode(outputs[0], skip_special_tokens=True).split("Bot:")[-1].strip()

    bubbles_sent = 0
    while reply_text and bubbles_sent < MAX_BUBBLE_COUNT:
        bubble = reply_text[:MAX_BUBBLE]
        reply_text = reply_text[MAX_BUBBLE:]
        log(f"[AI reply] conv={conv_id} bubble={bubble[:50]}")
        bubbles_sent += 1

    conv_histories.setdefault(conv_id, []).append({"role": "assistant", "content": reply_text})
