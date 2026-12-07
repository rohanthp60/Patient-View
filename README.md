# Kidney Views

An experimental multimodal classifier for comparing simulated kidney-disease views: a kidney image, four blood markers, and a generated clinical letter. It predicts whether the views agree, reflect different disease states, or include a corrupted view.

## Run the demo

Requires Python 3.12. Install dependencies and start Streamlit:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app loads the classifier checkpoint and downloads pretrained language models on first use. Select episode indices to create an image and record markers, then generate a clinical letter and submit the views. You can optionally corrupt a view to explore the predictions.

Clinical letters use local Ollama by default (`llama3.2:3b` at `http://localhost:11434`). Alternatively, choose Groq and set `GROQ_API_KEY` in the environment or a root-level `.env` file. `OLLAMA_BASE_URL` and `OLLAMA_MODEL` can override the Ollama defaults.

## Labels and data

- `0` — views agree
- `1` — views represent different disease states
- `2` — one view is corrupted

The kidney progression, images, measurements, and training examples are simulated. The classifier and sentence-level NLI scores are for experimentation only; they are not validated for clinical use.

## Download large assets

The dataset and trained checkpoint are excluded from Git. Replace these placeholders with links to the hosted files:

- Data archive (extract into `data/`): [Insert data download link](INSERT_DATA_DOWNLOAD_URL)
- Model checkpoint (save as `models/checkpoint/multimodal_classifier_final.pt`): [Insert checkpoint download link](INSERT_CHECKPOINT_DOWNLOAD_URL)

Training data is in `data/train.json`; held-out evaluation data is in `data/test.json`. To train the classifier, run:

```bash
python -m models.train_multimodal
```

The trained checkpoint is saved under `models/checkpoint/`.

## Project files

- `app.py` - Streamlit demo for generating and checking the three views.
- `episodes.py` and `organ.py` - kidney progression simulation and blood-marker measurements.
- `render.py` - renders simulated kidney states as images.
- `llm.py` - sends clinical-letter prompts to local Ollama or Groq.
- `dataset/eval_dataset.py` - creates multimodal examples from simulated episodes.
- `models/multimodal_classifier.py` - combines image, blood-marker, and letter features.
- `models/clinical_letter_nli.py` - scores support and contradiction between letters and markers.
- `models/train_multimodal.py` and `models/evaluate_multimodal.py` - train and evaluate the classifier.
- `data/` - synthetic training and held-out evaluation examples; download separately.
- `models/checkpoint/` - trained classifier checkpoint used by the demo; download separately.
- `notebooks/` - exploratory Jupyter notebooks.
- `ai_logs/` - AI-use log in Markdown and PDF.
- `decision_memo/` - project decisions and results in Markdown and PDF.
- `tests/` - automated tests for simulation, models, data, and rendering.
- `output/` and `reprodcution results/` - generated images, plots, and saved results; reproduction results are excluded from Git.
- `task` - original project assignment brief.
- `Dockerfile` and `requirements*.txt` - container setup and Python dependencies.
