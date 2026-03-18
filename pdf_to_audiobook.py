#!/usr/bin/env python3
"""LangGraph agent: PDF -> OCR -> ElevenLabs TTS (chapter-wise)."""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple, TypedDict

import fitz  # PyMuPDF
import pytesseract
import requests
from PIL import Image
from langgraph.graph import END, StateGraph


ELEVENLABS_TTS_URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"


@dataclass
class Chapter:
    start: int  # 1-based inclusive
    end: int    # 1-based inclusive
    title: str


class AgentState(TypedDict, total=False):
    config_path: str
    config: Dict
    results: List[str]


def sanitize_filename(name: str) -> str:
    name = name.strip()
    name = re.sub(r"[\\/*?:\"<>|]+", "_", name)
    name = re.sub(r"\s+", " ", name)
    return name[:120] if name else "chapter"


def parse_range(r: str) -> Tuple[int, int]:
    m = re.match(r"^\s*(\d+)\s*-\s*(\d+)\s*$", r)
    if not m:
        raise ValueError(f"Invalid range '{r}'. Expected format like '1-3'.")
    a, b = int(m.group(1)), int(m.group(2))
    if a < 1 or b < 1 or b < a:
        raise ValueError(f"Invalid range '{r}'.")
    return a, b


def parse_chapters(items: List[List[str]]) -> List[Chapter]:
    if not isinstance(items, list):
        raise ValueError("Chapters must be a list of [\"from-to\", \"title\"] entries.")

    out: List[Chapter] = []
    for idx, item in enumerate(items, start=1):
        if not (isinstance(item, (list, tuple)) and len(item) == 2):
            raise ValueError(f"Chapter entry #{idx} must have 2 items: [\"from-to\", \"title\"].")
        page_range, title = item[0], item[1]
        if not isinstance(page_range, str) or not isinstance(title, str):
            raise ValueError(f"Chapter entry #{idx} values must be strings.")
        start, end = parse_range(page_range)
        out.append(Chapter(start=start, end=end, title=title.strip()))
    return out


def ocr_page(doc: fitz.Document, page_number_1based: int, dpi: int, lang: str) -> str:
    page = doc[page_number_1based - 1]
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    return pytesseract.image_to_string(img, lang=lang)


def chunk_text(text: str, max_chars: int = 2500) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: List[str] = []
    current = ""

    for s in sentences:
        if not s:
            continue
        if len(s) > max_chars:
            for i in range(0, len(s), max_chars):
                part = s[i:i + max_chars]
                if current:
                    chunks.append(current.strip())
                    current = ""
                chunks.append(part.strip())
            continue

        if len(current) + len(s) + 1 <= max_chars:
            current = f"{current} {s}".strip()
        else:
            chunks.append(current.strip())
            current = s

    if current:
        chunks.append(current.strip())

    return chunks


def tts_chunk(
    text: str,
    api_key: str,
    voice_id: str,
    model_id: str,
    stability: float,
    similarity_boost: float,
    retries: int = 3,
) -> bytes:
    url = ELEVENLABS_TTS_URL.format(voice_id=voice_id)
    headers = {
        "xi-api-key": api_key,
        "accept": "audio/mpeg",
        "content-type": "application/json",
    }
    payload = {
        "text": text,
        "model_id": model_id,
        "voice_settings": {
            "stability": stability,
            "similarity_boost": similarity_boost,
        },
    }

    last_err = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=120)
            if resp.status_code == 200:
                return resp.content
            last_err = f"HTTP {resp.status_code}: {resp.text[:500]}"
        except requests.RequestException as e:
            last_err = str(e)

        if attempt < retries:
            time.sleep(2 * attempt)

    raise RuntimeError(f"ElevenLabs TTS failed after {retries} attempts: {last_err}")


def chapter_text_from_ocr(doc: fitz.Document, chapter: Chapter, dpi: int, lang: str) -> str:
    texts = []
    total_pages = len(doc)
    if chapter.end > total_pages:
        raise ValueError(
            f"Chapter '{chapter.title}' asks for page {chapter.end}, "
            f"but PDF has only {total_pages} pages."
        )

    for p in range(chapter.start, chapter.end + 1):
        print(f"  OCR page {p} ...")
        page_text = ocr_page(doc, p, dpi=dpi, lang=lang)
        texts.append(page_text)

    return "\n\n".join(texts).strip()


def save_chapter_audio(
    chapter: Chapter,
    text: str,
    out_dir: str,
    api_key: str,
    voice_id: str,
    model_id: str,
    stability: float,
    similarity_boost: float,
    max_chars: int,
) -> str:
    chunks = chunk_text(text, max_chars=max_chars)
    if not chunks:
        raise ValueError(f"No OCR text found for chapter '{chapter.title}'.")

    audio_parts: List[bytes] = []
    for i, c in enumerate(chunks, start=1):
        print(f"  TTS chunk {i}/{len(chunks)} ...")
        audio = tts_chunk(
            text=c,
            api_key=api_key,
            voice_id=voice_id,
            model_id=model_id,
            stability=stability,
            similarity_boost=similarity_boost,
        )
        audio_parts.append(audio)

    filename = f"{chapter.start:04d}-{chapter.end:04d}_{sanitize_filename(chapter.title)}.mp3"
    out_path = os.path.join(out_dir, filename)

    with open(out_path, "wb") as f:
        for part in audio_parts:
            f.write(part)

    return out_path


def load_config_node(state: AgentState) -> AgentState:
    config_path = state["config_path"]
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    required = ["pdf_path", "chapters", "output_dir", "voice_id"]
    missing = [k for k in required if k not in config]
    if missing:
        raise ValueError(f"Missing required config keys: {', '.join(missing)}")

    return {"config": config}


def process_node(state: AgentState) -> AgentState:
    config = state["config"]

    eleven_api_key = os.getenv("ELEVENLABS_API_KEY", "").strip()
    openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not eleven_api_key:
        raise ValueError("ELEVENLABS_API_KEY is not set in the environment.")
    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY is not set in the environment.")

    pdf_path = config["pdf_path"]
    chapters = parse_chapters(config["chapters"])
    output_dir = config["output_dir"]

    model_id = config.get("model_id", "eleven_multilingual_v2")
    ocr_lang = config.get("ocr_lang", "eng")
    dpi = int(config.get("dpi", 220))
    max_chars = int(config.get("max_chars", 2500))
    stability = float(config.get("stability", 0.45))
    similarity_boost = float(config.get("similarity_boost", 0.75))

    os.makedirs(output_dir, exist_ok=True)

    print(f"Opening PDF: {pdf_path}")
    doc = fitz.open(pdf_path)
    results: List[str] = []

    try:
        for ch in chapters:
            print(f"\nProcessing chapter: {ch.title} ({ch.start}-{ch.end})")
            text = chapter_text_from_ocr(doc, ch, dpi=dpi, lang=ocr_lang)

            txt_path = os.path.join(
                output_dir,
                f"{ch.start:04d}-{ch.end:04d}_{sanitize_filename(ch.title)}.txt",
            )
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(text)

            audio_path = save_chapter_audio(
                chapter=ch,
                text=text,
                out_dir=output_dir,
                api_key=eleven_api_key,
                voice_id=config["voice_id"],
                model_id=model_id,
                stability=stability,
                similarity_boost=similarity_boost,
                max_chars=max_chars,
            )
            results.append(audio_path)
            print(f"  Saved audio: {audio_path}")
            print(f"  Saved text : {txt_path}")
    finally:
        doc.close()

    return {"results": results}


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("load_config", load_config_node)
    graph.add_node("process", process_node)
    graph.set_entry_point("load_config")
    graph.add_edge("load_config", "process")
    graph.add_edge("process", END)
    return graph.compile()


def main() -> int:
    parser = argparse.ArgumentParser(description="LangGraph agent for PDF -> OCR -> ElevenLabs TTS")
    parser.add_argument("--config", required=True, help="Path to config JSON")
    args = parser.parse_args()

    if not os.path.isfile(args.config):
        print(f"Config not found: {args.config}", file=sys.stderr)
        return 1

    app = build_graph()
    app.invoke({"config_path": args.config})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
