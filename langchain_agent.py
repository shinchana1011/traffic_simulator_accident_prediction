# langchain_agent.py

import os
import requests
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
load_dotenv(env_path)

print("GROQ KEY LOADED:", os.getenv("GROQ_API_KEY"))     


PREDICT_URL = "http://127.0.0.1:5000/predict"
EXPLAIN_URL = "http://127.0.0.1:5000/explain"


llm = ChatGroq(
    temperature=0.3,
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.1-8b-instant"
)


prompt_template = """
You are an intelligent traffic safety assistant.
A machine learning model returned the following summary:

Prediction: {prediction}
Accident Probability: {probability:.2f}
Factors from model: {reasons}

Explain clearly, in simple human language:
1. Why the model predicted this.
2. What these factors mean for real traffic.
3. Give exactly 3 practical safety actions to reduce risk.

Keep the answer short and easy to understand.
"""

prompt = PromptTemplate(
    template=prompt_template,
    input_variables=["prediction", "probability", "reasons"]
)
chain = prompt | llm | StrOutputParser()


def get_model_prediction(payload: dict):
    """Call /predict from ML model server."""
    try:
        r = requests.post(PREDICT_URL, json=payload, timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": f"Prediction API failed: {str(e)}"}


def get_model_explain(payload: dict):
    """Call /explain from ML model server."""
    try:
        r = requests.post(EXPLAIN_URL, json=payload, timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": f"Explanation API failed: {str(e)}"}


def generate_explanation(payload: dict):
    """Combine ML explanation + Groq LLM natural language reasoning."""
    
    model_expl = get_model_explain(payload)

    if "error" in model_expl:
        return {"error": model_expl["error"]}

    reasons = ", ".join(model_expl.get("reasons", []))
    prediction = model_expl.get("prediction", "Unknown")
    prob = model_expl.get("probability", 0.0)

    llm_output = chain.invoke({
        "prediction": prediction,
        "probability": prob,
        "reasons": reasons
    })

    return {
        "model_explain": model_expl,
        "llm_explanation": llm_output
    }

if __name__ == "__main__":
    sample = {
        "avgSpeed": 35,
        "avgHeadway": 1.8,
        "density": 45,
        "weather": "rain"
    }

    print("\nML Prediction:", get_model_prediction(sample))
    print("\nFull Explanation:\n", generate_explanation(sample))
