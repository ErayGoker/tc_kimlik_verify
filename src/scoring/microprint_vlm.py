import base64
import json
import os
import re
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import requests

DEFAULT_MODEL = "Qwen/Qwen2.5-VL-72B-Instruct"
DEFAULT_ENDPOINT = "https://router.huggingface.co/v1/chat/completions"
DEFAULT_UPSCALE = 6

PROMPT = (
    "IMAGE 1 is a REFERENCE: the genuine MICROPRINT pattern of a real Turkish ID "
    "card - a fine, ordered, continuous line/character structure.\n"
    "IMAGE 2 is a SUSPECT strip cropped from the same microprint area of a card "
    "under test.\n"
    "Do NOT read text. Judge ONLY how much IMAGE 2 fine texture RESEMBLES the "
    "genuine ordered pattern of IMAGE 1, versus being random dots / grainy speckle "
    "(photocopy) or blank/blurry (no texture at all).\n"
    "Respond with STRICT JSON only:\n"
    '{"resemblance_percent": <0-100>, "verdict": "genuine" | "fake" | '
    '"unreadable", "reason": "<short explanation>"}'
)


@dataclass
class MicroprintVLMResult:
    resemblance_percent: Optional[int]
    verdict: str
    reason: str
    raw: str = ""

    @property
    def ok(self) -> bool:
        return self.verdict in ("genuine", "fake", "unreadable")


def _encode_data_uri(img: np.ndarray, upscale: int) -> str:
    if upscale and upscale > 1:
        img = cv2.resize(
            img, (img.shape[1] * upscale, img.shape[0] * upscale),
            interpolation=cv2.INTER_CUBIC,
        )
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("PNG encode başarısız")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _parse_json(text: str) -> dict:
    t = text.strip()
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        t = m.group(0)
    return json.loads(t)


def score_against_reference(
    suspect_crop: np.ndarray,
    reference_crop: np.ndarray,
    *,
    model: str = DEFAULT_MODEL,
    api_key: Optional[str] = None,
    endpoint: str = DEFAULT_ENDPOINT,
    timeout: int = 120,
    upscale: int = DEFAULT_UPSCALE,
) -> MicroprintVLMResult:
    """Compare a suspect microprint crop against a genuine reference via a VLM.

    api_key falls back to the HF_TOKEN env var; never hard-code it.
    """
    api_key = api_key or os.environ.get("HF_TOKEN")
    if not api_key:
        raise RuntimeError("HF_TOKEN yok (export HF_TOKEN=...)")

    content = [
        {"type": "text", "text": PROMPT},
        {"type": "image_url", "image_url": {"url": _encode_data_uri(reference_crop, upscale)}},
        {"type": "image_url", "image_url": {"url": _encode_data_uri(suspect_crop, upscale)}},
    ]
    body = {"model": model, "temperature": 0, "messages": [{"role": "user", "content": content}]}

    try:
        resp = requests.post(
            endpoint, headers={"Authorization": f"Bearer {api_key}"},
            json=body, timeout=timeout,
        )
    except requests.exceptions.RequestException as e:
        return MicroprintVLMResult(None, "error", f"Bağlantı hatası: {e}")

    if resp.status_code != 200:
        return MicroprintVLMResult(
            None, "error", f"HTTP {resp.status_code}: {resp.text[:200]}", resp.text[:200]
        )

    raw = resp.json()["choices"][0]["message"]["content"]
    try:
        d = _parse_json(raw)
    except (json.JSONDecodeError, ValueError):
        return MicroprintVLMResult(None, "error", f"JSON parse edilemedi: {raw[:150]}", raw)

    rp = d.get("resemblance_percent")
    return MicroprintVLMResult(
        resemblance_percent=int(rp) if isinstance(rp, (int, float)) else None,
        verdict=str(d.get("verdict", "?")),
        reason=str(d.get("reason", "")),
        raw=raw,
    )
