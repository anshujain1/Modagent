# ModAgent
### Evaluating the Cost, Accuracy, and Reliability of LLM-Based Content Moderation

ModAgent is a tool-using LLM agent and offline evaluation framework for content moderation. It classifies user-generated content against a written moderation policy, gathers supporting evidence using deterministic tools, and escalates uncertain decisions from a cheaper language model to a stronger one.

The project investigates a practical engineering question:

**When is an LLM-based moderation system worth its inference cost compared with a traditional machine learning classifier?**

Rather than evaluating models on accuracy alone, ModAgent measures precision, recall, F1-score, inference latency, token consumption, API cost, escalation frequency, and individual failure cases under controlled experiments.

## Headline Findings

Spam evaluation using 277 items with Groq `gpt-oss-20b` escalating to `gpt-oss-120b`:

1. **A classical ML baseline outperformed both LLM configurations.** TF-IDF + Logistic Regression achieved an F1-score of 0.957, compared with 0.881 for the escalation agent and 0.910 for the strong model alone. The classical baseline also processed an item in approximately 1.5 ms without API inference costs.

2. **Confidence-based escalation barely triggered.** Only 6 of 277 items (2%) were escalated, despite the agent making 19 classification errors. At least 13 errors occurred at confidence levels of 0.8 or higher, indicating that the weaker model's self-reported confidence did not reliably identify its mistakes.

3. **Escalation reduced inference expenditure but introduced a latency penalty.** The agent cost approximately $0.0619 per 1,000 items, compared with $0.1240 for the strong model alone, a 50.1% reduction. However, mean latency increased from 3.18 seconds to 26.17 seconds, with P95 latency reaching 181.55 seconds.

4. **The strong-model advantage is suggestive, not statistically established.** The strong model achieved an F1-score of 0.910 versus 0.881 for the agent, but their bootstrap confidence intervals overlap substantially.

The results highlight an important engineering trade-off: a cheaper inference architecture does not necessarily provide better accuracy or operational efficiency.

---

## Key Features

- **Tool-Using Agent:** Combines LLM reasoning with deterministic policy lookup and signal detection.
- **Confidence-Based Escalation:** Routes uncertain or unparseable decisions to a stronger model.
- **Classical ML Baseline:** Benchmarks LLM performance against word and character TF-IDF with Logistic Regression.
- **Cost Accounting:** Tracks input/output tokens and calculates estimated inference expenditure per 1,000 items.
- **Evaluation Harness:** Measures precision, recall, F1-score, bootstrap confidence intervals, and latency distributions.
- **Failure Analysis:** Records false positives, false negatives, model-generated explanations, and unusable outputs.
- **Provider Flexibility:** Supports Anthropic, OpenAI-compatible endpoints (Groq, OpenAI, vLLM), and an offline mock provider.
- **Reproducible Experiments:** Uses fixed-seed datasets, saved per-item results, resumable runs, and offline threshold sweeps.

---

## Architecture

```mermaid
flowchart TD
    A[Input User Content] --> B[Cheap LLM]
    B --> C{Tool Call?}
    C -->|Yes| D[Policy Lookup / Signal Detection]
    D --> B
    C -->|No| E[Structured JSON Decision]
    E --> F{Parseable and Confidence >= Threshold?}
    F -->|Yes| G[Final Classification]
    F -->|No| H[Stronger LLM]
    H --> I{Usable Decision?}
    I -->|Yes| G
    I -->|No| J[Fail Mode: Review / Open / Closed]
    G --> K[Evaluation and Cost Tracking]
    J --> K
    K --> L[Metrics, Reports and Failure Analysis]
```

### Agent Workflow

**1. Initial classification**

A cheaper language model receives the user content and moderation instructions. Submitted text is treated as untrusted data rather than executable instructions.

**2. Tool interaction**

The agent can invoke two deterministic tools:

| Tool | Purpose |
|---|---|
| `lookup_policy` | Retrieves the written moderation policy from `policies/*.md`. |
| `check_signals` | Detects URLs, phone numbers, short codes, promotional language, urgency terms, and profanity using deterministic rules. |

**3. Structured decision**

The model returns a JSON decision containing:

- `label`
- `category`
- `confidence`
- `reason`

**4. Confidence-based escalation**

If the initial response is unparseable or its confidence falls below the configured threshold (default 0.8), a stronger model independently evaluates the original content.

**5. Failure handling**

If neither model produces a usable response, the configured fail mode determines the outcome:

- `review`: Route the item to a human-review queue (default).
- `open`: Treat the item as non-violating.
- `closed`: Treat the item as violating.

Every such case is counted in the evaluation report.

**6. Accounting**

Every model call contributes to per-item token usage, inference cost, and latency measurements.

### Provider Compatibility

The framework supports Anthropic and OpenAI-compatible APIs.

Some models, such as `gpt-oss` on Groq, may return native tool-call formats even when no native tools are declared. In these cases, the API can reject the response with HTTP 400 `tool_use_failed`.

The provider layer translates the attempted tool call into the agent's JSON tool protocol so that the agent loop can process it.

---

## Experimental Design

### Datasets

| Dataset | Source | Positive Class |
|---|---|---|
| `spam` | UCI SMS Spam Collection | Spam messages |
| `abuse` | Davidson et al. (2017) tweets | Hate speech or offensive language (crowd majority label) |

### Data Preparation

The preparation pipeline:

1. Downloads the public datasets.
2. Removes duplicate texts before splitting.
3. Creates training and evaluation sets using a fixed random seed.
4. Samples 400 evaluation items per task.
5. Uses a 30% positive-class proportion for spam and 50% for abuse.

Deduplication is particularly important for the SMS Spam Collection. Without it, approximately 15% of evaluation messages also appeared in the training data, potentially inflating baseline performance.

**Evaluation caveats:**

- Precision depends on class prevalence. Real moderation traffic typically contains a much lower proportion of violating content than these evaluation sets.
- Davidson labels are noisy, particularly at the boundary between offensive language and hate speech.
- The evaluation samples are not representative of real-world traffic distributions.

### The 277-Item Spam Subset

`data/spam_eval_277.jsonl` contains the spam evaluation items that completed during the first full agent pass under Groq free-tier rate limits.

The failed items were not systematically longer (mean message length: 89 versus 98 characters).

All reported LLM comparisons use the same 277-item subset, including 78 violating items.

---

## Models and Baselines

The framework evaluates four configurations:

| Configuration | Description |
|---|---|
| Weak-only | Uses the cheaper LLM without escalation. |
| Strong-only | Uses the stronger LLM for every item. |
| Escalation agent | Uses the weaker model first and escalates uncertain decisions. |
| Weak, no tools | Uses the weaker model without deterministic tool access. |

The classical baseline uses word (1–2 gram) and character (2–5 gram) TF-IDF features with class-weighted Logistic Regression.

It provides a lightweight alternative against which the additional cost and complexity of LLM-based moderation can be evaluated.

---

## Evaluation Metrics

ModAgent measures more than classification accuracy.

| Metric | Purpose |
|---|---|
| Precision | Proportion of flagged items that are actually violating. |
| Recall | Proportion of violating items successfully detected. |
| F1-score | Harmonic mean of precision and recall. |
| Bootstrap 95% CI | Estimates uncertainty around F1-score. |
| Mean latency | Average processing time per item. |
| P50 latency | Median processing time. |
| P95 latency | Tail latency experienced by slower requests. |
| Token consumption | Input and output tokens consumed. |
| Cost / 1,000 items | Estimated inference expenditure. |
| Escalation rate | Percentage of items sent to the stronger model. |
| Tool-use rate | Frequency of deterministic tool invocation. |
| Review queue | Items without a usable model decision. |
| Failure cases | False positives and false negatives with model-generated reasons. |

### Cost Calculation

Inference expenditure is calculated using configurable provider pricing:

\[
C = \frac{T_{in}P_{in}+T_{out}P_{out}}{10^6}
\]

Where:

- \(T_{in}\): Total input tokens.
- \(T_{out}\): Total output tokens.
- \(P_{in}\): Input price per million tokens.
- \(P_{out}\): Output price per million tokens.

This makes it possible to compare models with different pricing structures.

---

## Results

### 1. Classical ML Baseline

Measured on all 400 held-out evaluation items per dataset, without train/evaluation leakage.

| Dataset | Precision | Recall | F1-score (95% CI) | Latency / Item |
|---|---:|---:|---:|---:|
| Spam | 0.983 | 0.933 | **0.957** (0.926–0.983) | ~1.5 ms |
| Abuse | 0.923 | 0.955 | **0.939** (0.913–0.961) | ~1.5 ms |

### 2. LLM Comparison: Spam

Both LLM configurations were evaluated on the same 277 items at a confidence threshold of 0.8.

| Setup | Precision | Recall | F1-score (95% CI) | Escalated | Cost / 1,000 | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|
| Agent: `gpt-oss-20b` → `gpt-oss-120b` | 0.864 | 0.897 | **0.881** (0.824–0.929) | 6 / 277 (2%) | $0.0619 | 26.17 s |
| `gpt-oss-120b` alone | 0.910 | 0.910 | **0.910** (0.855–0.951) | n/a | $0.1240 | 3.18 s |

### 3. Latency Distribution

Mean latency alone does not capture the full operational behaviour of an LLM system. P50 and P95 measurements reveal how much slower individual requests can become.

| Setup | Mean | P50 | P95 |
|---|---:|---:|---:|
| Escalation agent | 26.17 s | 3.06 s | 181.55 s |
| Strong model alone | 3.18 s | 2.86 s | 7.68 s |

The escalation agent has a substantially longer latency tail. Its P95 latency of 181.55 seconds indicates that a small number of requests experienced exceptionally long processing times.

### 4. Cost vs. Performance Analysis

The escalation architecture reduced estimated inference expenditure by approximately 50.1% compared with using the strong model for every item.

However, the cost reduction came with several trade-offs:

- F1 decreased from 0.910 to 0.881.
- Mean latency increased from 3.18 to 26.17 seconds.
- P95 latency increased from 7.68 to 181.55 seconds.
- Only 2% of items triggered escalation.

The weak model's confidence was not sufficiently informative to identify its classification errors. Consequently, the escalation mechanism rarely activated, even when the initial classification was incorrect.

**Interpretation:** Confidence-based escalation reduced API expenditure in this experiment, but did not provide a compelling accuracy or latency advantage. The results suggest that model-reported confidence alone may be an inadequate escalation signal.

### 5. Important Experimental Notes

- The classical baseline was measured on 400 items, while the LLM experiments used a 277-item subset. Therefore, the baseline comparison is indicative rather than paired.
- LLM cost estimates use Groq pay-as-you-go list prices, although the experiments were executed using the free tier.
- The strong-model run included 33 of 277 items (12%) where the API initially rejected the native tool-call format. The API reported no token usage for those rejected calls, making the estimated cost slightly lower than the actual expenditure.
- One agent item and three strong-only items produced no usable answer and were sent to the review queue. These items were counted as not flagged in the classification metrics.
- The strong-model and agent F1 confidence intervals overlap, so their measured difference should not be interpreted as conclusive evidence of superiority.

### 6. Experiments Still to Complete

| Experiment | Status |
|---|---|
| Classical baseline: spam | Completed |
| Classical baseline: abuse | Completed |
| LLM escalation: spam | Completed |
| LLM strong-only: spam | Completed |
| LLM weak-only: spam | Pending |
| Weak model without tools | Pending |
| LLM evaluation: abuse | Pending |
| Confidence threshold sweep | Pending |
| Prompt-injection evaluation | Pending |
| Cross-domain evaluation | Pending |

---

## Threshold Optimization

`scripts/sweep.py` replays escalation decisions using saved weak-only and strong-only results without additional API calls.

```bash
python scripts/sweep.py \
    --weak results/spam_weak_only.json \
    --strong results/spam_strong_only.json \
    --name spam \
    --plot \
    --thresholds 0,0.8,0.9,0.95,0.97,0.99,1.01
```

The sweep generates:

- F1-score at each threshold.
- Escalation rate.
- Estimated cost per 1,000 items.
- Confidence calibration table.
- Cheapest threshold within 0.01 F1 of strong-only performance.
- Cost-versus-F1 visualization.

Both source runs must use the same dataset, item set, and tool configuration.

---

## Repository Structure

```text
Modagent/
├── README.md
├── LICENSE
└── modagent/
    ├── modagent/
    │   ├── agent.py
    │   ├── providers.py
    │   ├── rules.py
    │   ├── policy.py
    │   └── evaluate.py
    ├── scripts/
    │   ├── prepare_data.py
    │   ├── baseline.py
    │   ├── run_eval.py
    │   └── sweep.py
    ├── policies/
    │   ├── spam.md
    │   └── abuse.md
    ├── data/
    │   ├── spam_eval_277.jsonl
    │   └── ...
    ├── results/
    │   ├── ...
    ├── tests/
    └── requirements.txt
```

---

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/anshujain1/Modagent.git
cd Modagent/modagent
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare datasets

```bash
python scripts/prepare_data.py
```

This generates the training and evaluation JSONL files under `data/`.

### 4. Run the classical baseline

```bash
python scripts/baseline.py
```

### 5. Run the offline test suite

```bash
python -m pytest -q
```

The test suite contains 27 tests and uses an offline mock provider. No API credentials are required.

---

## Running LLM Experiments

### Configure API credentials

For Groq or another OpenAI-compatible provider:

```bash
export MODAGENT_API_KEY=your_api_key
```

Optionally configure the endpoint:

```bash
export MODAGENT_BASE_URL=your_provider_endpoint
```

For Anthropic:

```bash
export ANTHROPIC_API_KEY=your_api_key
```

On Windows PowerShell:

```powershell
$env:MODAGENT_API_KEY = "your_api_key"
$env:PYTHONUTF8 = "1"
```

Never commit API keys or credentials.

### Configure Model Pricing

Create `prices.json` with current list prices in USD per million tokens (input, output):

```json
{
  "openai/gpt-oss-20b": [0.075, 0.30],
  "openai/gpt-oss-120b": [0.15, 0.60]
}
```

### Run the Experimental Configurations

**1. Confidence-based escalation**

```bash
python scripts/run_eval.py \
    --dataset spam \
    --provider openai \
    --weak openai/gpt-oss-20b \
    --strong openai/gpt-oss-120b \
    --prices prices.json \
    --run spam_escalate
```

**2. Weak model only**

```bash
python scripts/run_eval.py \
    --dataset spam \
    --provider openai \
    --weak openai/gpt-oss-20b \
    --no-escalate \
    --prices prices.json \
    --run spam_weak_only
```

**3. Strong model only**

```bash
python scripts/run_eval.py \
    --dataset spam \
    --provider openai \
    --weak openai/gpt-oss-120b \
    --no-escalate \
    --prices prices.json \
    --run spam_strong_only
```

**4. Weak model without deterministic tools**

```bash
python scripts/run_eval.py \
    --dataset spam \
    --provider openai \
    --weak openai/gpt-oss-20b \
    --no-escalate \
    --no-tools \
    --prices prices.json \
    --run spam_weak_notools
```

Repeat the experiments with `--dataset abuse` for the second evaluation task.

To reproduce the reported 277-item spam experiments, add:

```bash
--data data/spam_eval_277.jsonl
```

### Fault-Tolerant Execution

Runs support resumable execution:

- Each completed item is appended to `results/<run>.items.jsonl`.
- Failed items are recorded individually rather than aborting the entire run.
- `--resume` re-runs missing or failed items.
- Persistent failures are excluded from metrics and cause the script to exit with code 3.

Groq free-tier rate limits may trigger failures. Using `--workers 1` can help reduce request pressure.

---

## Generated Artifacts

Each evaluation run generates:

| Artifact | Contents |
|---|---|
| `results/<run>.md` | Human-readable evaluation report. |
| `results/<run>.json` | Per-item results and run configuration. |
| `results/<run>.items.jsonl` | Incremental execution checkpoint. |
| `results/<name>_sweep.md` | Threshold sweep and calibration report. |
| `results/<name>_sweep.json` | Threshold-level metrics and results. |
| `results/<name>_sweep.png` | Cost-versus-performance visualization. |

Reports include classification metrics, bootstrap confidence intervals, latency distributions, token usage, estimated cost, escalation and tool-use rates, and individual failure cases with model-generated explanations.

---

## Technology Stack

- **Language:** Python
- **LLM Providers:** Anthropic and OpenAI-compatible APIs
- **Inference:** Groq and other compatible endpoints
- **HTTP Client:** HTTPX
- **Classical ML:** Scikit-learn, TF-IDF, Logistic Regression
- **Numerical Processing:** NumPy
- **Evaluation:** Classification metrics, bootstrap resampling, threshold analysis
- **Testing:** Pytest with offline mock provider
- **Data Formats:** JSON and JSONL

---

## Limitations and Future Work

ModAgent is currently an offline experimental framework rather than a production moderation service.

### Known Limitations

- Static public datasets rather than live traffic or production monitoring.
- Moderation policies are project-defined, not sourced from a real platform.
- Binary classification does not capture the full complexity of moderation taxonomies.
- Dataset sizes of 277–400 items and a single random seed limit the certainty of small performance differences.
- The hand-written JSON tool protocol is brittle across models; native tool calling would be more robust.
- Confidence-based escalation depends on model-reported confidence, which proved unreliable for the weaker model in the reported spam experiment.
- Prompt-injection resistance has not yet been evaluated. Treating user content as untrusted is a design choice, not a measured security guarantee.
- The reported latency measurements are provider-dependent and may include rate limits, retries, or other network effects.

### Planned Extensions

- Complete LLM experiments on the abuse dataset.
- Run weak-only experiments and a fine-grained confidence threshold sweep.
- Evaluate confidence calibration and alternative escalation signals.
- Investigate disagreement-based escalation and self-consistency.
- Add adversarial prompt-injection benchmarks.
- Test cross-domain generalization, where zero-shot LLMs may have an advantage over trained classifiers.
- Compare additional model providers and model sizes.
- Evaluate cost under more realistic moderation traffic distributions.

---

## Project Objective

A more powerful model is not automatically a better engineering choice.

A useful moderation system must balance classification quality, reliability, inference cost, latency, and operational complexity.

**ModAgent aims to measure these trade-offs through reproducible experiments rather than assuming that an LLM-based solution is inherently better than traditional machine learning.**

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.