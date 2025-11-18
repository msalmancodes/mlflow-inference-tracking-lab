# MLflow Inference Tracking Lab

## Overview
This lab demonstrates MLflow experiment tracking for LLM inference using OpenAI's GPT models.

## Setup
```bash
python3 -m venv mlflow_env
source mlflow_env/bin/activate
pip install mlflow openai pandas
```

## Run
```bash
export OPENAI_API_KEY="your-key"
python3 mlflow_inference_lab.py
mlflow ui
```

## What It Does
- Experiments with 3 different prompts (concise, detailed, vc_style)
- Tests 3 GPT-5 models
- Tracks metrics: latency, cost, tokens, response length
- Logs all results to MLflow

## View Results
Open http://localhost:5000 after running `mlflow ui`
