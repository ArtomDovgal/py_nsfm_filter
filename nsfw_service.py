from fastapi import FastAPI, UploadFile
from fastapi.responses import JSONResponse
from transformers import pipeline
from PIL import Image
import io

app = FastAPI()

# Модель NSFW
print("🔄 Завантаження моделі...")
classifier = pipeline(
    "image-classification",
    model="./models/nsfw_model",
    feature_extractor="./models/nsfw_model",
    use_fast=True
)
print("✅ Модель готова!")

@app.post("/check-image")
async def check_image(file: UploadFile):
    try:
        image_bytes = await file.read()
        img = Image.open(io.BytesIO(image_bytes))
        result = classifier(img)

        top_label = result[0]['label']
        score = result[0]['score']

        return JSONResponse(content={
            "label": top_label,
            "score": score,
            "is_nsfw": top_label.lower() == "nsfw"
        })

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
