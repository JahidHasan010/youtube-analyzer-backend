
# ================= app.py ================= #
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel
from typing import List, Union, Dict, Any
import pandas as pd
import pickle as pkl
import logging
import emoji
import base64
import re
import io
from wordcloud import WordCloud
from dotenv import load_dotenv
import uvicorn
import asyncio
from starlette.concurrency import run_in_threadpool
from datetime import datetime, timezone

# ================= Setup ================= #
load_dotenv()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# ================= FastAPI App ================= #
app = FastAPI()

# CORS configuration

extension_id = os.getenv("EXTENSION_ID")
origins = [
    f"chrome-extension://{extension_id}",
    f"https://chrome.google.com"
]


app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)





# ================= Request Models ================= #
class PredictionRequest(BaseModel):
    # accept strings or dict objects
    comments: List[Union[str, Dict[str, Any]]]

class CloudRequest(BaseModel):
    text: str

# ================= Global / Startup ================= #
data_lock = asyncio.Lock()

# Load processor & model once
try:
    with open("models/transformer.pkl", "rb") as f:
        processor = pkl.load(f)
    logging.info("Processor loaded successfully")
except Exception as e:
    logging.error(f"Error loading processor: {e}")
    processor = None

try:
    with open("models/best_model.pkl", "rb") as f:
        model = pkl.load(f)
    logging.info("Model loaded successfully")
except Exception as e:
    logging.error(f"Error loading model: {e}")
    model = None

# ================= Utility Functions ================= #
def extract_emojis(text: str) -> List[str]:
    try:
        return [c for c in text if c in emoji.EMOJI_DATA]
    except AttributeError:
        return [c for c in text if c in emoji.EMOJI_ALIAS_UNICODE_ENGLISH]

def assign_topic(text: str) -> str:
    text_lower = text.lower()
    if "audio" in text_lower or "sound" in text_lower or "music" in text_lower:
        return "Audio"
    elif "video" in text_lower or "edit" in text_lower or "cinematography" in text_lower:
        return "Video Quality"
    elif "caption" in text_lower or "subtitle" in text_lower:
        return "Accessibility"
    else:
        return "Content"

def get_strength(prob: float, threshold: float = 0.7) -> str:
    return "strong" if prob >= threshold else "weak"

def get_timestamp() -> str:
    """Return current UTC timestamp in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat()

def normalize_timestamp(raw_ts):
    """
    Accept ISO strings, numeric seconds or milliseconds, or None.
    Return ISO8601 UTC string.
    """
    if not raw_ts:
        return get_timestamp()
    # numeric
    if isinstance(raw_ts, (int, float)):
        v = int(raw_ts)
        if v < 1_000_000_000_000:  # seconds
            v = v * 1000
        return datetime.fromtimestamp(v / 1000, timezone.utc).isoformat()
    raw = str(raw_ts)
    if raw.isdigit():
        v = int(raw)
        if v < 1_000_000_000_000:
            v = v * 1000
        return datetime.fromtimestamp(v / 1000, timezone.utc).isoformat()
    try:
        dt = datetime.fromisoformat(raw)
        return dt.astimezone(timezone.utc).isoformat()
    except Exception:
        return get_timestamp()

# ================= Routes ================= #
@app.get("/")
def read_root():
    return {"Title": "Welcome to YouTube Comment Analyzer"}

# -------------------- /predict -------------------- #
@app.post("/predict")
async def predict(request: PredictionRequest):
    if not request.comments:
        return JSONResponse(content={"Error": "No comments provided"}, status_code=400)

    try:
        # flatten to text only for predict
        texts = [
            c.get("text") if isinstance(c, dict) else str(c)
            for c in request.comments
        ]

        df_comments = pd.DataFrame({"clean_comment": texts})
        final_data = processor.transform(df_comments)
        preds = model.predict(final_data)
        probs = model.predict_proba(final_data)

        mapping = {0: "negative", 1: "neutral", 2: "positive"}
        results = []

        logging.info("========== /predict request ==========")
        for text, label, prob in zip(texts, preds, probs):
            sentiment = mapping.get(label, "unknown")
            confidence = max(prob)
            strength = get_strength(confidence)
            topic = assign_topic(text)
            emojis = extract_emojis(text)
            timestamp = get_timestamp()

            result = {
                "text": text,
                "sentiment": sentiment,
                "strength": strength,
                "topic": topic,
                "emojis": emojis,
                "timestamp": timestamp,
            }
            results.append(result)

            # logging.info(f"Comment: {text}")
            # logging.info(f" → Sentiment: {sentiment} ({strength}, conf={confidence:.2f})")
            # logging.info(f" → Topic: {topic} | Emojis: {emojis} | Time: {timestamp}")
            # logging.info("--------------------------------------------")

        response = {"timestamp": get_timestamp(), "predictions": results}
        logging.info("========== /predict done ==========\n")
        return response
    except Exception as e:
        logging.error(f"/predict error: {e}", exc_info=True)
        return JSONResponse(content={"Error": str(e)}, status_code=500)

# -------------------- /analyze -------------------- #
@app.post("/analyze")
async def analyze(request: PredictionRequest):
    if not request.comments:
        return JSONResponse(content={"Error": "No comments provided"}, status_code=400)

    cumulative_data = {
        "total_comments": 0,
        "counts": {"positive": 0, "neutral": 0, "negative": 0},
        "breakdown": {
            "positive": {"strong": 0, "weak": 0},
            "neutral": {"strong": 0, "weak": 0},
            "negative": {"strong": 0, "weak": 0},
        },
        "topics": {},
        "emoji_counts": {},
        "word_freq": {},
        "comments_out": [],
    }

    try:
        raw_comments = request.comments
        texts, metas = [], []

        for item in raw_comments:
            if isinstance(item, dict):
                text = item.get("text") or item.get("clean_comment") or ""
                metas.append(item)
            else:
                text = str(item)
                metas.append({})
            texts.append(text)

        df_comments = pd.DataFrame({"clean_comment": texts})
        final_data = processor.transform(df_comments)
        preds = model.predict(final_data)
        probs = model.predict_proba(final_data)

        mapping = {0: "negative", 1: "neutral", 2: "positive"}
        batch_emojis = {}

        logging.info("========== /analyze request ==========")
        async with data_lock:
            for meta, text, label, prob in zip(metas, texts, preds, probs):
                sentiment = mapping.get(label, "unknown")
                confidence = max(prob)
                strength = get_strength(confidence)
                topic = assign_topic(text)

                emojis = meta.get("emojis") if meta.get("emojis") else extract_emojis(text)
                incoming_ts = meta.get("timestamp") or meta.get("publishedAt")
                timestamp = normalize_timestamp(incoming_ts)

                cumulative_data["total_comments"] += 1
                cumulative_data["counts"][sentiment] += 1
                cumulative_data["breakdown"][sentiment][strength] += 1
                if topic not in cumulative_data["topics"]:
                    cumulative_data["topics"][topic] = {"positive": 0, "neutral": 0, "negative": 0}
                cumulative_data["topics"][topic][sentiment] += 1

                for e in emojis:
                    cumulative_data["emoji_counts"][e] = cumulative_data["emoji_counts"].get(e, 0) + 1
                    batch_emojis[e] = batch_emojis.get(e, 0) + 1

                clean_text = re.sub(r"[^\w\s]", " ", text.lower())
                for w in clean_text.split():
                    if len(w) > 1:
                        cumulative_data["word_freq"][w] = cumulative_data["word_freq"].get(w, 0) + 1

                comment_data = {
                    "id": meta.get("id") or cumulative_data["total_comments"],
                    "text": text,
                    "sentiment": sentiment,
                    "sentimentStrength": strength,
                    "topic": topic,
                    "emojis": emojis,
                    "timestamp": timestamp,
                }
                cumulative_data["comments_out"].append(comment_data)

                # logging.info(f"[{timestamp}] ID {comment_data['id']} | {sentiment.upper()} ({strength})")
                # logging.info(f" → Comment: {text}")
                # logging.info(f" → Topic: {topic} | Emojis: {emojis}")
                # logging.info("--------------------------------------------")

        wordcloud_base64 = None
        if cumulative_data["word_freq"]:
            def generate_wc():
                wc = WordCloud(width=800, height=400).generate_from_frequencies(cumulative_data["word_freq"])
                img_io = io.BytesIO()
                wc.to_image().save(img_io, format="PNG")
                img_io.seek(0)
                return "data:image/png;base64," + base64.b64encode(img_io.getvalue()).decode()

            wordcloud_base64 = await run_in_threadpool(generate_wc)

        top_emojis = sorted(batch_emojis.items(), key=lambda x: x[1], reverse=True)
        top_words = sorted(cumulative_data["word_freq"].items(), key=lambda x: x[1], reverse=True)[:50]

        logging.info("========== Batch Summary ==========")
        logging.info(f"Total comments: {cumulative_data['total_comments']}")
        logging.info(f"Sentiment counts: {cumulative_data['counts']}")
        logging.info(f"Sentiment breakdown: {cumulative_data['breakdown']}")
        logging.info(f"Topic distribution: {cumulative_data['topics']}")
        logging.info(f"Top emojis: {top_emojis[:10]}")
        logging.info(f"Top words: {top_words[:10]}")
        logging.info("========== /analyze done ==========\n")

        return {
            "timestamp": get_timestamp(),
            "total_comments": cumulative_data["total_comments"],
            "counts": cumulative_data["counts"],
            "breakdown": cumulative_data["breakdown"],
            "topics": cumulative_data["topics"],
            "emojis": top_emojis,
            "emoji_counts": cumulative_data["emoji_counts"],
            "words": top_words,
            "comments": cumulative_data["comments_out"],
            "wordcloud_url": wordcloud_base64,
        }
    except Exception as e:
        logging.error(f"/analyze error: {e}", exc_info=True)
        return JSONResponse(content={"Error": str(e)}, status_code=500)

# -------------------- /generate_wordcloud -------------------- #
@app.post("/generate_wordcloud")
async def generate_wordcloud(request: CloudRequest):
    if not request.text:
        return JSONResponse(content={"Error": "No text provided"}, status_code=400)

    try:
        def generate_wc():
            wc = WordCloud(width=800, height=400).generate(request.text)
            img_io = io.BytesIO()
            wc.to_image().save(img_io, format="PNG")
            img_io.seek(0)
            return img_io.getvalue()

        img_bytes = await run_in_threadpool(generate_wc)
        return Response(content=img_bytes, media_type="image/png")
    except Exception as e:
        logging.error(f"/generate_wordcloud error: {e}", exc_info=True)
        return JSONResponse(content={"Error": str(e)}, status_code=500)

# ================= Run Server ================= #
if __name__ == "__main__":
    logging.info("Starting FastAPI server on port 8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)

# uvicorn app:app --host 127.0.0.1 --port 8000 --reload

# conda activate "C:\Users\Surface\Desktop\Gen AI Project\New_youtube\n_venv"






# models/best_model.pkl