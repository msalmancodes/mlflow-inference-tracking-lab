# mlflow_inference_lab.py
import mlflow
from openai import OpenAI
import time

client = OpenAI()

mlflow.set_experiment("openai-prompt-experiments")

pitch_text = """
Our startup, EcoBottle, makes biodegradable water bottles. 
The global water bottle market is $200B. We've sold 500 units.
We're seeking $1M for manufacturing scale-up.
"""

prompts = {
    "concise": "Rate this pitch 1-10 on clarity, market, and traction. Be brief.",
    
    "detailed": """Analyze this startup pitch across:
1. Problem-solution fit
2. Market opportunity 
3. Traction evidence
4. Funding ask reasonableness
Provide scores 1-10 for each.""",
    
    "vc_style": """You're a VC partner. Would you take a meeting? 
Explain why/why not in 3 bullet points."""
}

models = ["gpt-5-2025-08-07", "gpt-5-mini-2025-08-07", "gpt-5-nano-2025-08-07"]

# Run experiments
for model in models:
    for prompt_name, prompt_template in prompts.items():
        
        with mlflow.start_run(run_name=f"{model}_{prompt_name}"):
            
            mlflow.log_param("model", model)
            mlflow.log_param("prompt_template", prompt_name)
            mlflow.log_param("prompt_length", len(prompt_template))
            
            start = time.time()
            
            # REMOVED temperature - causing the error
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": prompt_template},
                    {"role": "user", "content": pitch_text}
                ]
            )
            
            duration = time.time() - start
            
            result = response.choices[0].message.content
            tokens_used = response.usage.total_tokens
            
            # Generic cost calculation (adjust when pricing is known)
            cost = (tokens_used / 1000) * 0.0001  # placeholder rate
            
            mlflow.log_metric("response_length", len(result))
            mlflow.log_metric("tokens_used", tokens_used)
            mlflow.log_metric("latency_sec", duration)
            mlflow.log_metric("cost_usd", cost)
            
            mlflow.log_text(result, "response.txt")
            
            print(f"\n{'='*60}")
            print(f"Model: {model} | Prompt: {prompt_name}")
            print(f"Cost: ${cost:.6f} | Tokens: {tokens_used} | Time: {duration:.2f}s")
            print(f"Response:\n{result[:200]}...")

print("\n✅ Experiments complete! View in MLflow UI:")
print("Run: mlflow ui")
print("Open: http://localhost:5000")