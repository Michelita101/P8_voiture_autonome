import io
import base64

import numpy as np
from PIL import Image

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse, StreamingResponse

import keras
from keras.models import load_model

import tensorflow as tf
from keras.saving import register_keras_serializable

from src.utils.inference import predict_mask, colorize_mask

@register_keras_serializable()
def resize_to_16x32(t):
    return tf.image.resize(t, (16, 32), method='bilinear')


# Autoriser explicitement la désérialisation non-safe des lambda
keras.config.enable_unsafe_deserialization()

MODEL_PATH = "/Users/michele/Library/CloudStorage/GoogleDrive-michele.dewerpe@me.com/Mon Drive/INGENIEUR_IA/P8_voiture_autonome/models/deeplabv3plus_model.keras"
print(f"Chargement du modèle depuis : {MODEL_PATH}")
model = load_model(MODEL_PATH, compile=False)
print("Modèle chargé avec succès ;-)")

app = FastAPI(
    title="DeepLabV3+ Segmentation API",
    description="API de segmentation sémantique (projet voiture autonome - OC)",
    version="1.0.0"
)


# HEALTH CHECK
@app.get("/health")
def health():
    return {"status": "ok"}


# PREDICTION JSON
@app.post("/predict")
async def predict_json(file: UploadFile = File(...)):
    """
    Retourne le masque sous forme de liste JSON (H x W)
    """
    # Lecture du fichier
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    # Sauvegarde temporaire en mémoire
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    buf.seek(0)

    # Lance la prédiction
    mask = predict_mask(buf, model)

    # Conversion en liste Python pour JSON
    mask_list = mask.tolist()

    return {"mask": mask_list}


# PREDICTION IMAGE COLORISEE EN PNG
@app.post("/predict-image")
async def predict_image(file: UploadFile = File(...)):
    """
    Retourne un PNG colorisé encodé en Base64
    """
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    # Buffer mémoire pour l'inférence
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    buf.seek(0)

    # Prédiction
    mask = predict_mask(buf, model)

    # Colorisation
    colorized = colorize_mask(mask)

    # Conversion en PNG Base64
    output_buffer = io.BytesIO()
    colorized.save(output_buffer, format="PNG")
    encoded_png = base64.b64encode(output_buffer.getvalue()).decode("utf-8")

    return JSONResponse(content={"image_base64": encoded_png})

@app.post("/predict-image-file")
async def predict_image_file(file: UploadFile = File(...)):
    """
    Retourne l'image PNG colorisée comme un vrai fichier téléchargeable.
    """
    contents = await file.read()

    # Lecture de l’image envoyée
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    # Passage en buffer mémoire
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    buf.seek(0)

    # Prédiction
    mask = predict_mask(buf, model)

    # Colorisation du mask
    colorized = colorize_mask(mask)

    # Conversion en PNG dans un buffer
    output_buffer = io.BytesIO()
    colorized.save(output_buffer, format="PNG")
    output_buffer.seek(0)

    # Response fichier (téléchargeable dans Swagger)
    return StreamingResponse(
        output_buffer,
        media_type="image/png",
        headers={
            "Content-Disposition": 'attachment; filename="segmentation.png"'
        }
    )
