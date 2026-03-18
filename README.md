# PDF to Audio (LangGraph Agent)

This project converts selected PDF page ranges into chapter-wise MP3 files.
It renders pages to images, OCRs with Tesseract, then generates audio with ElevenLabs.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install Tesseract OCR:

```bash
# macOS (Homebrew)
brew install tesseract
```

## Configure

Set API keys as environment variables:

```bash
export ELEVENLABS_API_KEY="your_elevenlabs_key"
export OPENAI_API_KEY="your_openai_key"
```

## Config file

Edit `config.json` in this directory. Example format:

```json
{
  "pdf_path": "FileName.pdf",
  "chapters": [["1-3", "Chapter1_Sample"], ["18-45", "Chapter2_Sample"]],
  "output_dir": "output_dir",
  "voice_id": "YOUR_ELEVENLABS_VOICE_ID",
  "model_id": "eleven_multilingual_v2",
  "ocr_lang": "eng",
  "dpi": 220,
  "max_chars": 2500,
  "stability": 0.45,
  "similarity_boost": 0.75
}
```

## Run

```bash
python pdf_to_audiobook.py --config config.json
```

Outputs:
- One MP3 per chapter in `output_dir`
- One OCR text file per chapter in `output_dir`
