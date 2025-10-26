from transformers import pipeline

# Завантажуємо модель
classifier = pipeline("image-classification", model="Falconsai/nsfw_image_detection")

# Зберігаємо саму модель
classifier.model.save_pretrained("./models/nsfw_model")

# Спробуємо зберегти feature extractor або image processor
if hasattr(classifier, "feature_extractor") and classifier.feature_extractor is not None:
    classifier.feature_extractor.save_pretrained("./models/nsfw_model")
elif hasattr(classifier, "image_processor") and classifier.image_processor is not None:
    classifier.image_processor.save_pretrained("./models/nsfw_model")
else:
    print("⚠️ Модель не має feature_extractor або image_processor — нічого зберігати для препроцесингу.")
