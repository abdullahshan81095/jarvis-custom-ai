# ১. মডেল ফাইল ডাউনলোড করা
from google.colab import files
files.download("jarvis_ai_v1.joblib")

# ২. FastAPI সার্ভার ফাইল তৈরি করা (app.py)
app_code = """from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI(title="JARVIS Custom AI API")
bundle = joblib.load("jarvis_ai_v1.joblib")
model = bundle["model"]
direct_replies = bundle["direct_replies"]

class RouteRequest(BaseModel):
    text: str
    threshold: float = 0.35

@app.get("/")
def home():
    return {"status": "ok", "service": "jarvis-custom-ai-v1"}

@app.post("/route")
def route_message(req: RouteRequest):
    clean = req.text.strip().lower()
    for key, reply in direct_replies.items():
        if key in clean and len(clean) <= 35:
            return {
                "source": "local_direct",
                "lane": "chat",
                "confidence": 100.0,
                "reply": reply
            }

    pred = model.predict([req.text])[0]
    conf = float(max(model.predict_proba([req.text])[0]) * 100)
    if conf < req.threshold * 100:
        return {
            "source": "fallback_needed",
            "lane": "chat",
            "confidence": round(conf, 2),
            "reply": None
        }

    return {
        "source": "ml_lane",
        "lane": pred,
        "confidence": round(conf, 2),
        "reply": None
    }
"""

with open("app.py", "w", encoding="utf-8") as f:
    f.write(app_code)

with open("requirements.txt", "w", encoding="utf-8") as f:
    f.write("fastapi\nuvicorn\njoblib\nscikit-learn\npydantic\n")

print("Created app.py and requirements.txt!")
