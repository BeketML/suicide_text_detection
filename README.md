# Suicide Text Detection

**A text classifier for suicidal ideation in Russian and English posts.** It is XLM-RoBERTa, fine-tuned on about 775,000 public posts, with a FastAPI service and a Streamlit demo.

[![CI](https://github.com/BeketML/suicide_text_detection/actions/workflows/ci.yml/badge.svg)](https://github.com/BeketML/suicide_text_detection/actions/workflows/ci.yml)
[![Model on Hugging Face](https://img.shields.io/badge/Hugging%20Face-model-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/BeketML/suicide-detection-text)
![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.9-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> [!IMPORTANT]
> **This is a research project. It is not a medical or crisis tool.** It must not be used for diagnosis, for moderation, or for any decision about a person. If you or someone else may be in danger, contact your local emergency services. Free support lines by country: [findahelpline.com](https://findahelpline.com).

<img src="docs/images/streamlit-ui.png" alt="Streamlit demo with a text field, the predicted label and the score" width="520">

*The screenshot shows an earlier version of the demo. The current one also shows the notice above.*

## Pipeline

```mermaid
flowchart LR
    Sources["19 public datasets<br/>1,048,264 rows"] --> Dedup["Remove exact<br/>duplicates"]
    Dedup --> Clean["clean_text()"]
    Clean --> Data[("774,755 rows")]
    Data --> Train["Fine-tune<br/>XLM-RoBERTa"]
    Train --> Hub[("Hugging Face<br/>model")]

    User([Text]) --> API["FastAPI<br/>/predict"]
    API --> Clean2["clean_text()"] --> Model["Classifier"] --> Result([Label and score])
    Hub --> Model
```

Training and inference use the same cleaning function, [`src/preprocessing.py`](src/preprocessing.py). It removes HTML, links, emails, mentions and digits, converts emojis to words, and makes the text lowercase.

## Results

One training run, tested on a random 10% of the data:

| Metric | Test set |
|---|---|
| Accuracy | 0.9310 |
| F1, weighted | 0.9310 |
| Precision, weighted | 0.9310 |
| Recall, weighted | 0.9310 |
| Loss | 0.1900 |

Training stopped early, after 8,500 of 116,316 planned steps (0.22 of one epoch). The published model is the checkpoint of step 7,000, with a validation F1 of 0.9318. Source: the [training log](docs/images/training-log.png).

**This score is probably too optimistic.** Please read it together with these facts:

- **Near-duplicates in train and test.** Only texts that are exactly equal were removed. The two largest sources, 60% of all rows, are two versions of the same Reddit dataset: one with the original text, and one lemmatized and without stopwords. Thus, one version of a post can be in the training set and the other one in the test set.
- **Labels are not clinical.** Most of them come from the subreddit or from the source dataset. The model learns "looks like a post from r/SuicideWatch", not "this person is at risk".
- **The source can give the answer.** One source with 71,276 rows has only the label `suicide`. Of the Russian `suicide` texts, 99% come from one dataset, and many Russian texts with the other label look like news. The model can learn style and topic instead of meaning.
- **No results by language or source.** Russian is only 12% of the data, so the total score says little about Russian.

The per-class results of this run were not saved. The training script now writes them, with a confusion matrix, to `results/test_metrics.json`.

## Data

| Language | `non_suicide` | `suicide` | Total |
|---|---|---|---|
| English* | 328,203 | 351,837 | 680,040 |
| Russian | 62,166 | 32,168 | 94,334 |
| Kazakh | 372 | 9 | 381 |
| **Total** | **390,741** | **384,014** | **774,755** |

\* Every text that the language detector did not mark as Russian or Kazakh.

After the removal of duplicates, 16 sources stay. The largest ones:

| Source | Rows | Notes |
|---|---|---|
| [Suicide and Depression Detection](https://www.kaggle.com/datasets/nikhileswarkomati/suicide-watch) | 232,056 | Reddit, label from the subreddit |
| [suicide_prediction_dataset_phr](https://huggingface.co/datasets/vibhorag101/suicide_prediction_dataset_phr) | 231,226 | Lemmatized version of the same posts |
| Reddit posts for risk assessment | 71,276 | Only the label `suicide` |
| [Depressive and suicidal posts](https://data.mendeley.com/datasets/838dbcjpxb/1) | 64,028 | Russian, from VKontakte |
| [SWMH](https://huggingface.co/datasets/AIMH/SWMH) | 54,297 | Reddit, access on request, CC BY-NC 4.0 |
| Pre-suicidal signals | 32,419 | Mostly Russian tweets |
| 10 other sources | 89,453 | Reddit and Twitter |

The notebooks show how the data was [collected and cleaned](notebooks/01_preprocessing.ipynb), and the [analysis of lengths, languages and sources](notebooks/02_eda.ipynb). The dataset is not published here, because it contains posts by real people. For the same reason, the notebooks do not show any posts.

## Quick start

You need Python 3.11. The first start downloads the model from Hugging Face (about 1.1 GB).

```bash
git clone https://github.com/BeketML/suicide_text_detection.git
cd suicide_text_detection
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

uvicorn src.api:app                    # API: http://localhost:8000/docs
streamlit run app/streamlit_app.py     # demo, in a second terminal
```

Or only the API, with Docker:

```bash
docker build -t suicide-text-detection .
docker run -p 8000:8000 suicide-text-detection
```

| Variable | Default | Purpose |
|---|---|---|
| `SUICIDE_MODEL_PATH` | `BeketML/suicide-detection-text` | Local model folder or Hugging Face id |
| `SUICIDE_API_URL` | `http://localhost:8000/predict` | API address for the Streamlit demo |

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Check that the model is loaded |
| `POST` | `/predict` | Classify one text of 1 to 10,000 characters |

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"text": "Tomorrow I start a new job and I am a bit nervous"}'
```

The response has this form (the numbers are an example):

```json
{"label_id": 0, "label": "non_suicide", "confidence": 0.97, "device": "cpu"}
```

- `confidence` is the softmax score of the predicted class. It is not calibrated, and it is not the probability that a person is at risk.
- The model reads the first 512 tokens. The rest of a longer text has no effect.
- A text without words, for example only a link, gives `422`.
- The service does not write texts or labels to its log.
- There is no authentication, so do not make the service public.

## Training

```bash
pip install -r requirements-train.txt
python -m src.train --data data/all_data_cleaned.csv --output-dir results
SUICIDE_MODEL_PATH=results uvicorn src.api:app
```

The CSV file needs the columns `clean_text` and `label`. Notebook 01 creates it from the source datasets.

| Setting | Value |
|---|---|
| Base model | `FacebookAI/xlm-roberta-base` |
| Split | 80/10/10, stratified by label, seed 42 |
| Learning rate, batch size | 2e-5, 16 |
| Epochs, maximum length | 3, 512 tokens |
| Early stopping | 3 evaluations without a better validation F1, one evaluation every 500 steps |

To publish a model: `python scripts/upload_to_hub.py --repo-id your-name/model-name`.

## Development

```bash
pip install -r requirements-dev.txt
pytest          # uses a stub model, no download
ruff check .
```

```text
src/
  preprocessing.py   text cleaning for training and inference
  inference.py       loads the model and classifies a text
  api.py             FastAPI service
  train.py           training and evaluation
app/                 Streamlit demo
scripts/             upload to Hugging Face
notebooks/           data preparation and analysis
tests/               run in CI
```

## Ethics

- **Errors have a price.** A missed text can mean that nobody helps. A false alarm can lead to stigma or to unwanted contact. This project did not measure either risk.
- **Consent.** The authors of the posts did not write them for model training. Do not try to identify them.
- **Privacy.** A text about suicide is sensitive health data. Do not classify texts of other people without their permission.
- **Groups.** Bias by age, gender, dialect or culture was not tested.

## Limitations

- See the notes in [Results](#results): possible leakage, weak labels, and source effects.
- Irony, quotes, song lyrics, news and texts about the suicide of another person were not tested separately.
- The training log shows about 775,430 rows, and the notebook gives 774,755. Thus, the model was trained on a slightly different version of the data.
- The next step is a split by groups of similar texts, with results for each language and source.

## License

The code is under the [MIT license](LICENSE). Every source dataset has its own license, and some do not allow commercial use, for example SWMH. Check them before you use the data or the model.
