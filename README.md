# YouTube Comment Sentiment Analysis

Fine-tuned **DistilBERT** model that classifies YouTube comments into
**positive**, **neutral**, or **negative** sentiment, served via a
production-ready **FastAPI** REST API.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                       CLIENT REQUEST                             │
│            curl / Python requests / browser                      │
└──────────────────────────────┬───────────────────────────────────┘
                               │  HTTP POST /predict
                               ▼
┌──────────────────────────────────────────────────────────────────┐
│                     FastAPI (Uvicorn)                            │
│  ┌─────────────┐  ┌──────────────────┐  ┌────────────────────┐  │
│  │  /health    │  │   /predict       │  │  CORS + Logging    │  │
│  │  GET        │  │   POST           │  │  Middleware        │  │
│  └─────────────┘  └────────┬─────────┘  └────────────────────┘  │
└───────────────────────────┬┘─────────────────────────────────────┘
                            │
                            ▼
┌──────────────────────────────────────────────────────────────────┐
│                   SentimentPredictor                             │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  DistilBertTokenizerFast  →  SentimentClassifier          │  │
│  │  (max_length=128)            (DistilBERT + 3-class head)  │  │
│  └───────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────┘
                            │
                            ▼
               label + confidence + scores
```

---

## Project Structure

```
youtube-sentiment-analysis/
│
├── data/
│   ├── raw/                        # Raw scraped comments CSV
│   ├── processed/                  # train / val / test splits
│   └── scraper/
│       └── scrape_comments.py      # YouTube comment scraper
│
├── src/
│   ├── data_prep.py                # Text cleaning + VADER labelling + split
│   ├── dataset.py                  # PyTorch Dataset + DataLoader
│   ├── model.py                    # SentimentClassifier wrapper
│   ├── train.py                    # Training loop (AdamW + warmup + early stop)
│   ├── evaluate.py                 # Test evaluation + CV + baseline comparison
│   └── utils.py                    # Seeding, logging, metrics, plotting
│
├── baselines/
│   ├── tfidf_logreg.py             # TF-IDF + Logistic Regression
│   └── lstm_baseline.py            # Single-layer LSTM in PyTorch
│
├── app/
│   ├── main.py                     # FastAPI app (lifespan, routes, middleware)
│   ├── predict.py                  # SentimentPredictor (load + inference)
│   ├── schemas.py                  # Pydantic request/response models
│   └── config.py                   # Pydantic Settings (env / .env)
│
├── configs/
│   ├── training_config.yaml        # All training hyperparameters
│   └── inference_config.yaml       # Inference / API settings
│
├── docker/
│   ├── Dockerfile                  # Production image
│   ├── Dockerfile.dev              # Dev image (hot-reload)
│   └── .dockerignore
│
├── tests/
│   ├── test_dataset.py
│   ├── test_model.py
│   ├── test_predict.py
│   └── test_api.py
│
├── scripts/
│   ├── run_training.sh             # End-to-end training pipeline
│   ├── run_evaluation.sh           # Evaluation + baselines
│   ├── build_docker.sh             # Build + push Docker image
│   └── deploy_ec2.sh               # Deploy to AWS EC2
│
├── notebooks/                      # Jupyter exploration notebooks
├── results/                        # Generated artefacts (plots, reports)
├── logs/                           # Training and evaluation logs
├── best_model/                     # Saved after training
├── checkpoints/                    # Per-epoch checkpoints
│
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
├── .env.example
└── README.md
```

---

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/your-username/youtube-sentiment-analysis.git
cd youtube-sentiment-analysis

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Scrape YouTube comments

Create a text file `urls.txt` with one YouTube URL per line, then run:

```bash
python data/scraper/scrape_comments.py \
    --url-file urls.txt \
    --output data/raw/youtube_comments.csv \
    --max-comments 80000 \
    --per-video 5000
```

Or scrape a single video:

```bash
python data/scraper/scrape_comments.py \
    --url "https://www.youtube.com/watch?v=dQw4w9WgXcQ" \
    --output data/raw/youtube_comments.csv
```

### 3. Run the full training pipeline

```bash
bash scripts/run_training.sh
```

This runs in three steps:
1. **Data preparation** — cleans text, applies VADER labels, splits 80/10/10
2. **Training** — fine-tunes DistilBERT for up to 5 epochs with early stopping
3. **Evaluation** — generates classification report, confusion matrix, and plots

### 4. Run the API locally

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open [http://localhost:8000/docs](http://localhost:8000/docs) for interactive API docs.

---

## Docker

### Build and run with Docker Compose (recommended)

```bash
# Copy and configure environment variables
cp .env.example .env

# Build and start
docker-compose up --build

# Run in background
docker-compose up -d
```

### Manual Docker build

```bash
docker build -f docker/Dockerfile -t youtube-sentiment:latest .
docker run -p 8000:8000 --env-file .env youtube-sentiment:latest
```

### Build and push to Docker Hub

```bash
DOCKERHUB_USER=myusername PUSH=true bash scripts/build_docker.sh
```

---

## Deploy to AWS EC2

```bash
# 1. Push your image to Docker Hub first
DOCKERHUB_USER=myusername PUSH=true bash scripts/build_docker.sh

# 2. Deploy to EC2 (replace with your actual values)
EC2_IP=1.2.3.4 KEY=~/.ssh/mykey.pem DOCKERHUB_USER=myusername \
    bash scripts/deploy_ec2.sh
```

**EC2 prerequisites:**
- Instance type: t2.medium (2 vCPU, 4 GB RAM) or larger
- OS: Ubuntu 22.04
- Security group: inbound TCP 8000 open (and SSH port 22)

---

## API Usage

### Health check

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok",
  "model_loaded": true,
  "device": "cpu"
}
```

### Predict sentiment

```bash
curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "This is the best video I have ever seen!"}'
```

```json
{
  "label": "positive",
  "confidence": 0.9412,
  "scores": {
    "negative": 0.0213,
    "neutral": 0.0375,
    "positive": 0.9412
  },
  "inference_time_ms": 48.7
}
```

### Python requests

```python
import requests

API_URL = "http://localhost:8000/predict"

comments = [
    "Absolutely love this channel, keep it up!",
    "This video was a complete waste of my time.",
    "It was alright, nothing I hadn't seen before.",
]

for comment in comments:
    resp = requests.post(API_URL, json={"text": comment})
    result = resp.json()
    print(f"{result['label']:8s} ({result['confidence']:.2%})  |  {comment[:60]}")
```

---

## Model Performance

| Model                   | Macro-F1 | Notes                          |
|-------------------------|----------|--------------------------------|
| **DistilBERT** (ours)   | ~0.88    | Fine-tuned, 5-epoch max        |
| LSTM                    | ~0.74    | Embedding + 1-layer LSTM       |
| TF-IDF + LogReg         | ~0.79    | 50k features, bigrams          |

*Exact values depend on your dataset; run `bash scripts/run_evaluation.sh` to reproduce.*

---

## Running Tests

```bash
# Install dev dependencies
pip install -r requirements-dev.txt

# Run all tests
pytest tests/ -v

# Run only unit tests (no model required)
pytest tests/test_dataset.py tests/test_model.py tests/test_api.py -v

# Run with coverage
pytest tests/ --cov=src --cov=app --cov-report=term-missing
```

---

## Configuration

Edit `configs/training_config.yaml` to change hyperparameters:

| Parameter                  | Default                    | Description                             |
|----------------------------|----------------------------|-----------------------------------------|
| `model_name`               | `distilbert-base-uncased`  | HuggingFace model identifier            |
| `num_labels`               | `3`                        | Number of output classes                |
| `max_length`               | `128`                      | Max tokenisation length                 |
| `batch_size`               | `32`                       | Training batch size                     |
| `learning_rate`            | `2e-5`                     | AdamW learning rate                     |
| `weight_decay`             | `0.01`                     | L2 regularisation                       |
| `warmup_steps`             | `500`                      | Linear warmup steps                     |
| `num_epochs`               | `5`                        | Maximum training epochs                 |
| `early_stopping_patience`  | `2`                        | Stop if no improvement for N epochs     |
| `seed`                     | `42`                       | Random seed for reproducibility         |

---

## License

MIT License. See [LICENSE](LICENSE) for details.
