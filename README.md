# LLM Eval Toolkit

A framework for evaluating LLM-generated responses using lexical, semantic, RAG-specific, and LLM-as-a-judge metrics — with markdown reports and chart-based visualizations, a validated YAML config system, Docker support, and CI.

## Overview

This toolkit scores a batch of (query, response) examples — optionally with a reference answer and retrieved contexts — across a configurable set of metrics, and produces a JSON results file, a markdown report, a radar chart, and per-metric score histograms.

**Key capabilities:**

- 7 built-in metrics: BLEU, ROUGE-L, Semantic Similarity, Faithfulness, Context Relevancy, Answer Relevancy, and a multi-dimensional LLM Judge
- Deterministic, offline-friendly defaults — every metric except the LLM Judge runs with no API key and no network access
- Schema-validated YAML configuration (via Pydantic)
- Parallel evaluation across examples (`ThreadPoolExecutor`)
- JSON results, a markdown report, a radar chart, and score histograms
- Docker + docker-compose support
- GitHub Actions CI running the full test suite on every push/PR
- Pluggable metric registry — add your own metric in a few lines

## Design notes

A few choices worth calling out, since they differ from other eval frameworks you may have seen:

- **Semantic similarity** defaults to TF-IDF + cosine similarity rather than a neural model like BERTScore. This keeps the default path fast, deterministic, and dependency-light. A neural backend (`sentence-transformers`) is supported as an opt-in (`pip install ".[neural]"`) for when you want embedding-based scoring.
- **RAG metrics** (Faithfulness, Context Relevancy, Answer Relevancy) are computed as deterministic TF-IDF overlap scores by default, not via NLI decomposition or an LLM judge. This makes them reproducible and free to run at any scale; swap in your own implementation via the metric registry if you want LLM-graded RAG metrics instead.
- **LLM Judge** is provider-agnostic: OpenAI and Groq are both driven through the same `openai`-compatible client (Groq exposes an OpenAI-compatible endpoint), so adding another OpenAI-compatible provider is a one-line change.
- **Packaging** uses a plain `pyproject.toml` (PEP 621) + `requirements.txt` — no Poetry required, just `pip install -e .`.

## Installation

### Using pip

```bash
git clone <your-repo-url>
cd llm-eval-toolkit
pip install -e .
```

### Using Docker

```bash
git clone <your-repo-url>
cd llm-eval-toolkit
docker-compose build
```

## Quick Start

### 1. Set up your environment (only needed for the `judge` metric)

```bash
cp .env.example .env
# edit .env and add OPENAI_API_KEY and/or GROQ_API_KEY
```

### 2. Try it immediately, with no API key

```bash
evalforge --config examples/config_no_judge.yaml
```

This runs BLEU, ROUGE-L, Semantic Similarity, and the three RAG metrics against `benchmarks/sample_benchmark.jsonl` and writes results to `results/`.

### 3. Run the full metric set, including the LLM judge

```bash
evalforge --config examples/config.yaml
```

### 4. View results

- `results/results.json` — raw per-example scores
- `results/report.md` — human-readable markdown summary
- `results/radar_chart.png` — average score per metric
- `results/*_histogram.png` — score distribution per metric

## Usage

### Command-line interface

```bash
# Run with a config file
evalforge --config config.yaml

# Override the dataset path
evalforge --config config.yaml --benchmark benchmarks/custom.jsonl

# Override the output directory
evalforge --config config.yaml --output-dir results/experiment1

# Override parallel worker count
evalforge --config config.yaml --max-workers 8
```

### Python API

```python
from pathlib import Path
from evalforge import EvalRunner
from evalforge.metrics.lexical import BleuMetric, RougeLMetric
from evalforge.metrics.semantic import SemanticSimilarityMetric
from evalforge.reporting.markdown_report import generate_markdown_report
from evalforge.reporting.charts import generate_radar_chart, generate_score_histograms

runner = EvalRunner(
    metrics=[BleuMetric(), RougeLMetric(), SemanticSimilarityMetric()],
    max_workers=4,
)
results_df = runner.run("benchmarks/sample_benchmark.jsonl")

output_dir = Path("results")
output_dir.mkdir(exist_ok=True)

report_md = generate_markdown_report(results_df, "My Evaluation")
(output_dir / "report.md").write_text(report_md)

generate_radar_chart(results_df, str(output_dir / "radar_chart.png"))
generate_score_histograms(results_df, str(output_dir))
```

### Docker workflow

```bash
# Build
docker-compose build

# Run with the default example config
docker-compose run evalforge --config examples/config_no_judge.yaml

# Run with your own config
docker-compose run evalforge --config /app/examples/custom_config.yaml

# Debug inside the container
docker-compose run evalforge bash
```

## Configuration

Configuration is a YAML file validated by Pydantic (`evalforge/config.py`):

```yaml
eval_name: "My Evaluation"
dataset_path: "benchmarks/rag_benchmark.jsonl"

metrics:
  - bleu
  - rouge
  - semantic
  - faithfulness
  - context_relevancy
  - answer_relevancy
  - judge

judge:
  provider: "groq"          # or "openai"
  model: "llama-3.3-70b-versatile"
  dimensions:
    - accuracy
    - clarity
    - completeness

max_workers: 4
```

Unknown metric names or an invalid `max_workers` raise a validation error immediately, before any evaluation runs.

## Benchmark data format

A JSONL file, one example per line:

```json
{"query": "What is Python?", "response": "Python is a programming language.", "expected_answer": "Python is a high-level programming language.", "retrieved_contexts": ["Python is a popular programming language."]}
```

`expected_answer` and `retrieved_contexts` are optional — metrics that need them (e.g. BLEU needs `expected_answer`, Faithfulness needs `retrieved_contexts`) return a score of `0.0` with a `reason` in `details` if the field is missing, rather than failing the run.

## Architecture

### Project structure

```
llm-eval-toolkit/
├── src/evalforge/
│   ├── __init__.py          # public exports: EvalRunner, EvalConfig
│   ├── cli.py                # command-line interface (click)
│   ├── config.py             # Pydantic config models + YAML loading
│   ├── engine.py             # metric registry + parallel EvalRunner
│   ├── metrics/
│   │   ├── base.py           # Metric ABC + MetricOutcome dataclass
│   │   ├── lexical.py        # BLEU, ROUGE-L (implemented from scratch)
│   │   ├── semantic.py       # TF-IDF / optional neural similarity
│   │   ├── rag.py            # Faithfulness, Context/Answer Relevancy
│   │   └── judge.py          # multi-dimensional LLM-as-judge
│   ├── providers/
│   │   └── llm_client.py     # OpenAI-compatible client (OpenAI + Groq)
│   ├── reporting/
│   │   ├── markdown_report.py
│   │   └── charts.py         # radar chart + histograms
│   └── utils/
│       └── dataset.py        # JSONL loading
├── tests/                     # pytest suite, one file per module
├── benchmarks/                # sample JSONL benchmark data
├── examples/                  # example YAML configs
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── .github/workflows/ci.yml
```

### Metric system

Every metric implements `Metric.score()` and returns a `MetricOutcome`:

```python
from evalforge.metrics.base import Metric, MetricOutcome

class MyCustomMetric(Metric):
    key = "my_custom"
    display_name = "My Custom Metric"

    def score(self, query, response, reference=None, contexts=None) -> MetricOutcome:
        score = self._calculate(response, reference)
        return MetricOutcome(self.display_name, score, {"note": "any extra info"})
```

### Configuration system

```python
from evalforge.config import EvalConfig, JudgeConfig

config = EvalConfig(
    eval_name="My Evaluation",
    dataset_path="data.jsonl",
    metrics=["bleu", "rouge"],
    judge=JudgeConfig(provider="openai", model="gpt-4o-mini"),
)
```

## Adding a custom metric

### 1. Create your metric class

```python
# src/evalforge/metrics/custom.py
from .base import Metric, MetricOutcome

class MyCustomMetric(Metric):
    key = "my_custom"
    display_name = "My Custom Metric"

    def score(self, query, response, reference=None, contexts=None) -> MetricOutcome:
        score = self._your_calculation(response, reference)
        return MetricOutcome(self.display_name, score, {"key": "value"})
```

### 2. Register it

Add it to `METRIC_REGISTRY` in `src/evalforge/engine.py`:

```python
from .metrics.custom import MyCustomMetric

METRIC_REGISTRY = {
    "bleu": BleuMetric,
    "rouge": RougeLMetric,
    "my_custom": MyCustomMetric,
    # ...
}
```

### 3. Use it in a config

```yaml
metrics:
  - my_custom
  - bleu
```

## Testing

```bash
# Run all tests
pytest

# With coverage
pytest --cov=src/evalforge --cov-report=term-missing

# A single file
pytest tests/test_lexical.py

# Verbose
pytest -v
```

All tests run fully offline — the LLM Judge tests inject a fake client rather than calling a real API, and the CLI end-to-end test excludes the `judge` metric so no API key is required in CI.

## Development setup

```bash
pip install -e ".[dev]"
pytest --cov=src/evalforge
ruff check src/
```

## License

MIT — see [LICENSE](LICENSE).
