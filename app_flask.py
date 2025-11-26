from flask import Flask, request, jsonify
from predict_server import predict, explain, load_artifacts
from langchain_agent import generate_explanation

app = Flask(__name__)

@app.route("/", methods=["GET"])
def home():
    return "Traffic Accident Prediction API is running!"

artifacts = load_artifacts()

@app.route("/predict", methods=["POST"])
def predict_route():
    data = request.json
    output = predict(data)
    return jsonify(output)

@app.route("/explain", methods=["POST"])
def explain_route():
    data = request.json
    output = explain(data)
    return jsonify(output)

@app.route("/full_explanation", methods=["GET","POST"])
def llm_explain_route():
    data = request.json

    try:
        output = generate_explanation(data)
        return jsonify(output)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
