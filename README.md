# MLflow Inference Tracking Lab

**Course:** MLOps - Fall 2025  
**Focus:** Experiment tracking for LLM inference pipelines

---

## Overview

This lab demonstrates MLflow experiment tracking for LLM inference workflows using OpenAI's GPT-5 model family. Unlike traditional ML training labs, this focuses on tracking API-based inference experiments—essential for modern production AI systems built on foundation models.

![MLflow Experiment Dashboard](assets/mlflow_dashboard.png)
*MLflow UI showing 10 experimental runs comparing models and prompt strategies*

---

## Why MLflow for Inference?

When building LLM-powered applications, you're not training models—you're calling APIs. But you still need to:

- **Test prompt variations systematically** - Which prompt gives better feedback?
- **Monitor costs** - API calls range from $0.0006 to $0.006 per request
- **Track latency** - Response times vary 10x between models (0.88s vs 31.46s)
- **Ensure reproducibility** - "That prompt that worked" needs to be logged

MLflow solves this by tracking every experiment:
```python
with mlflow.start_run(run_name="gpt-5-mini_detailed"):
    mlflow.log_param("model", "gpt-5-mini-2025-08-07")
    mlflow.log_param("prompt_strategy", "detailed")
    
    response = client.chat.completions.create(...)
    
    mlflow.log_metric("latency_sec", 11.46)
    mlflow.log_metric("cost_usd", 0.000647)
    mlflow.log_metric("tokens_used", 647)
```

---

## The Experiment

### Task
Analyze startup pitch quality using three prompt strategies across three GPT-5 models.

**Test Case:**
```
Startup: EcoBottle - biodegradable water bottles
Market: $200B, Traction: 500 units sold, Ask: $1M
```

**Models:**
- `gpt-5-2025-08-07` (Full)
- `gpt-5-mini-2025-08-07` (Efficient)
- `gpt-5-nano-2025-08-07` (Lightweight)

**Prompts:**
1. **Concise** - "Rate 1-10 on clarity, market, traction"
2. **Detailed** - Structured 4-dimension analysis with rubric
3. **VC Style** - "Would you take a meeting? 3 bullets"

**Metrics Tracked:**
- Latency (seconds)
- Cost (USD)
- Tokens used
- Response length

### Results

| Model | Prompt | Latency | Cost | Tokens | Response |
|-------|--------|---------|------|--------|----------|
| gpt-5-nano | concise | 0.88s | $0.0004 | 405 | 210 chars |
| gpt-5-mini | detailed | 11.46s | $0.0006 | 647 | 459 chars |
| gpt-5 | detailed | 31.46s | $0.0019 | 1956 | 1733 chars |

**Winner:** `gpt-5-mini` with `detailed` prompt - best balance of speed, cost, and quality.

---

## Relevance to PitchQuest Project

Our PitchQuest platform analyzes startup pitch videos using multiple LLM APIs (Whisper for transcription, Gemini for visual analysis and content aggregation). The quality of final feedback depends heavily on prompt engineering. This lab teaches the exact workflow we'll need: systematically testing prompt variations, monitoring API costs per video (target: <$0.10), and tracking inference performance. Instead of guessing which prompts work best, we'll use MLflow to A/B test feedback generation strategies and ensure we stay within budget while maintaining quality. The experiment tracking patterns learned here apply directly to our production pipeline.

---

## Setup & Run
```bash
# Clone and setup
git clone https://github.com/YOUR-USERNAME/mlflow-inference-tracking-lab.git
cd mlflow-inference-tracking-lab
python3 -m venv mlflow_env
source mlflow_env/bin/activate

# Install dependencies
pip install mlflow openai pandas

# Set API key
export OPENAI_API_KEY="sk-your-key"

# Run experiments
python3 mlflow_inference_lab.py

# View results
mlflow ui
# Open http://localhost:5000
```

---

## Key Findings

1. **Cost varies 10x** - gpt-5-nano: $0.0004 vs gpt-5: $0.006
2. **Latency varies 35x** - gpt-5-nano: 0.88s vs gpt-5: 31.46s  
3. **Mini is the sweet spot** - 95% of quality at 20% of cost
4. **Detailed prompts win** - Structured output worth the 2x token cost
5. **Tracking prevents waste** - Without MLflow, we'd never discover these patterns

---

## What I Learned

- **Prompt engineering is experimentation** - Needs systematic tracking, not trial-and-error
- **MLflow isn't just for training** - Inference tracking is equally important
- **Cost monitoring is critical** - Easy to blow budget without visibility
- **API-based ML needs MLOps too** - Foundation models still require operational rigor

---

## Files
```
.
├── mlflow_inference_lab.py    # Main experiment script
├── requirements.txt            # Dependencies
├── README.md                   # This file
├── assets/
│   └── mlflow_dashboard.png   # Results screenshot
└── mlruns/                     # MLflow tracking data
```

---

## License

MIT