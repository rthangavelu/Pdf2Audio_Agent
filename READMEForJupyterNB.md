# Jupyter Notebook Usage (pdf2audio.ipynb)

This notebook runs the LangGraph-based agent to convert selected PDF page ranges into chapter-wise MP3 files.

## 1) Start Jupyter

From the project directory:

```bash
cd path/Pdf2Audio_Agent
jupyter notebook
```

Open `pdf2audio.ipynb` in the browser.

## 2) Install dependencies (if needed)

In a terminal (same environment you’ll use for Jupyter):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Make sure Tesseract is installed:

```bash
# macOS (Homebrew)
brew install tesseract
```

## 3) Set API keys

You can set these in the notebook (first code cell) or in your shell before launching Jupyter:

```bash
export ELEVENLABS_API_KEY="your_elevenlabs_key"
export OPENAI_API_KEY="your_openai_key"
```

## 4) Configure chapters

The notebook writes `config.json` in this format:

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

## 5) Execute the notebook

Run the cells in order:
1. Set API keys.
2. Write `config.json`.
3. Invoke the LangGraph agent.

Outputs:
- MP3 files for each chapter in `output_dir`
- OCR text files for each chapter in `output_dir`
