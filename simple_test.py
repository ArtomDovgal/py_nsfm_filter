from transformers import pipeline
from PIL import Image

# Завантажуємо локальну модель (офлайн)
classifier = pipeline(
    "image-classification",
    model="./models/nsfw_model",
    feature_extractor="./models/nsfw_model",
    use_fast=True
)

# Перевіримо картинку
img = Image.open("C:\\Users\\Lenovo\\Downloads\\23993_5min.jpg")

result = classifier(img)
print(result)
