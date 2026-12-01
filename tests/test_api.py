"""API tests against the real exported model (models/custom_cnn_v1).

    python -m pytest tests -q
"""
import base64
import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.main import app

EXAMPLES = Path(__file__).resolve().parents[1] / "app" / "examples"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # runs the lifespan, so the model is loaded once
        yield c


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def example(name: str) -> bytes:
    return (EXAMPLES / name).read_bytes()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model": "custom_cnn_v1"}


def test_model_card_has_limitations_and_disclaimer(client):
    card = client.get("/model").json()
    assert card["classes"] == ["glioma", "meningioma", "pituitary", "no_tumor"]
    assert "Not a medical device" in card["disclaimer"]
    assert card["known_limitations"]


def test_predict_shape_and_probabilities(client):
    r = client.post("/predict", files={"file": ("x.jpg", example("meningioma_512.jpg"), "image/jpeg")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["prediction"] in body["probabilities"]
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
    assert body["tumour_probability"] == pytest.approx(1 - body["probabilities"]["no_tumor"], abs=1e-6)
    assert "gradcam" not in body
    assert body["warnings"] == []  # 512x512 grayscale: no reliability warning


def test_known_examples_are_classified_as_labelled(client):
    for name, label in [("glioma_512.jpg", "glioma"), ("meningioma_512.jpg", "meningioma"),
                        ("pituitary_512.jpg", "pituitary"), ("no_tumor.jpg", "no_tumor")]:
        body = client.post("/predict", files={"file": (name, example(name), "image/jpeg")}).json()
        assert body["prediction"] == label, (name, body["probabilities"])


def test_non_512_image_gets_reliability_warning(client):
    body = client.post("/predict", files={"file": ("m.jpg", example("meningioma_small_missed.jpg"), "image/jpeg")}).json()
    assert any("512x512" in w for w in body["warnings"])


def test_explain_returns_png(client):
    r = client.post("/predict?explain=true",
                    files={"file": ("x.jpg", example("glioma_512.jpg"), "image/jpeg")})
    gc = r.json()["gradcam"]
    img = Image.open(io.BytesIO(base64.b64decode(gc["png_base64"])))
    assert img.format == "PNG" and img.size == (224, 224)
    assert gc["explained_class"] == r.json()["prediction"]


def test_colour_image_warns(client):
    rgb = np.zeros((256, 256, 3), np.uint8)
    rgb[..., 0] = 200  # strongly red
    body = client.post("/predict", files={"file": ("c.png", png_bytes(Image.fromarray(rgb)), "image/png")}).json()
    assert any("colour" in w for w in body["warnings"])


def test_not_an_image_is_415(client):
    r = client.post("/predict", files={"file": ("x.jpg", b"definitely not an image", "image/jpeg")})
    assert r.status_code == 415


def test_tiny_image_is_422(client):
    r = client.post("/predict", files={"file": ("t.png", png_bytes(Image.new("L", (20, 20))), "image/png")})
    assert r.status_code == 422


def test_too_large_is_413(client, monkeypatch):
    monkeypatch.setenv("BTC_MAX_UPLOAD_MB", "0.001")
    r = client.post("/predict", files={"file": ("x.jpg", example("glioma_512.jpg"), "image/jpeg")})
    assert r.status_code == 413
