from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import pandas as pd
import os
import json
from datetime import datetime

# =====================================================
# 1️⃣ Flask Setup
# =====================================================
app = Flask(__name__)

# =====================================================
# 2️⃣ Load ML Model & Dataset
# =====================================================
model = joblib.load("governance_model.pkl")
df = pd.read_csv("citizen_services.csv")

# Ensure priority_score exists
if 'priority_score' not in df.columns:
    df['priority_score'] = (
        0.35 * df['risk_score'] +
        0.25 * df['impact_score'] +
        0.2 * (1 - df['avg_sla_hours'] / (df['avg_sla_hours'].max() + 1))
    ).round(2)

# =====================================================
# 3️⃣ Gemini Setup (Lazy Initialization)
# =====================================================
os.environ["GRPC_ENABLE_FORK_SUPPORT"] = "0"  # Fix for Windows gRPC freeze
gemini_model = None


def get_gemini():
    """Load Gemini model only when required."""
    global gemini_model
    if gemini_model is None:
        import google.generativeai as genai
        genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
        try:
            gemini_model = genai.GenerativeModel("models/gemini-2.5-flash")
            print("✅ Gemini 2.5 Flash model loaded.")
        except Exception:
            gemini_model = genai.GenerativeModel("models/gemini-2.5-pro")
            print("⚠️ Fallback: Gemini 2.5 Pro model loaded.")
    return gemini_model


# =====================================================
# 4️⃣ Utility Functions
# =====================================================
def log(level, msg):
    """Simple logger for debugging clarity."""
    print(f"[{datetime.now().strftime('%H:%M:%S')}] [{level.upper()}] {msg}")


def compute_kpis(df):
    """Compute department-level KPIs."""
    return df.groupby('service').agg({
        'open_requests': 'sum',
        'risk_score': 'mean',
        'impact_score': 'mean',
        'priority_score': 'mean'
    }).reset_index()


# =====================================================
# 5️⃣ Routes
# =====================================================
@app.route('/')
def index():
    """Landing page."""
    return render_template("index.html")


@app.route('/dashboard')
def dashboard():
    """Dashboard + Gemini insights with fallback and logging."""
    log("info", "Request received for /dashboard endpoint.")
    dept_summary = compute_kpis(df)

    # Truncate data for Gemini safety (avoid excessive tokens)
    summary_text = dept_summary.head(15).to_string(index=False)
    log("debug", f"Data summary created for prompt. Starts with: '{summary_text[:120]}...'")

    insights = "AI Insights are loading..."
    try:
        gemini = get_gemini()
        if not gemini:
            raise Exception("Gemini model initialization failed.")

        prompt = f"""
        You are an AI Governance Advisor for the Maharashtra Government.
        Based on this department data (truncated for brevity):
        {summary_text}

        Generate actionable, structured insights grouped by department.
        Each department section should start with its name and include 3–5 bullet points.
        """

        log("info", "Calling Gemini API...")
        response = gemini.generate_content(prompt)

        # Universal Gemini text extractor
        extracted_text = None
        if hasattr(response, "text") and response.text:
            extracted_text = response.text
            log("debug", "Extracted Gemini insights using .text.")
        elif hasattr(response, "candidates") and response.candidates:
            parts = []
            for c in response.candidates:
                if hasattr(c, "content") and hasattr(c.content, "parts"):
                    for p in c.content.parts:
                        if hasattr(p, "text"):
                            parts.append(p.text)
            extracted_text = "\n".join(parts).strip() if parts else None
            log("debug", "Extracted Gemini insights from candidates/parts.")
        else:
            log("warning", "Gemini returned unexpected structure.")
            extracted_text = str(response)

        # Fallback model if no output
        if not extracted_text:
            log("warning", "Empty output detected, retrying with Gemini Pro...")
            import google.generativeai as genai
            pro_model = genai.GenerativeModel("models/gemini-2.5-pro")
            response2 = pro_model.generate_content(prompt)
            extracted_text = getattr(response2, "text", "⚠️ No output even from fallback model.")

        # Format and clean up insights
        insights = extracted_text.strip().replace('*', '•').replace(' -', ' •')
        log("success", "AI insights successfully parsed.")

    except Exception as e:
        log("error", f"Error during AI insight generation: {e}")
        insights = f"⚠️ Gemini error: {e}"

    print("\n🧠 Final Gemini Insights Output:\n", insights[:400], "\n")

    return render_template(
        "dashboard.html",
        data=json.loads(dept_summary.to_json(orient="records")),
        insights=insights
    )


@app.route('/predict_risk', methods=['POST'])
def predict_risk():
    """Predict service delay risk."""
    data = request.json
    X = np.array([[data['open_requests'], data['avg_sla_hours'],
                   data['risk_score'], data['impact_score']]])
    pred = model.predict(X)[0]
    return jsonify({"delay_risk": "High" if pred == 1 else "Low"})


@app.route('/prioritize', methods=['POST'])
def prioritize():
    """Compute priority score."""
    d = request.json
    priority = (
        0.35 * d['risk_score'] +
        0.25 * d['impact_score'] +
        0.2 * (1 - d['sla_ratio']) +
        0.1 * d['equity_weight'] +
        0.1 * d['sentiment_alert'] -
        0.15 * d['duplicate_prob']
    )
    return jsonify({"priority_score": round(max(0, min(priority, 1)), 2)})


@app.route('/chatbot', methods=['POST'])
def chatbot():
    """AI Chatbot for citizen queries."""
    data = request.json
    user_query = data.get("query", "").strip()
    if not user_query:
        return jsonify({"reply": "Please enter a valid query."})

    df_preview = df.head(10).to_dict(orient='records')
    prompt = f"""
    You are an official AI assistant for the Government of Maharashtra.
    Use this dataset: {df_preview}.
    Citizen Query: "{user_query}"

    Provide a helpful, factual, and friendly official response.
    """
    try:
        gemini = get_gemini()
        response = gemini.generate_content(prompt)
        reply = getattr(response, "text", None)
        if not reply and hasattr(response, "candidates"):
            reply = response.candidates[0].content.parts[0].text
        return jsonify({"reply": reply.strip() if reply else "⚠️ No AI reply generated."})
    except Exception as e:
        return jsonify({"reply": f"Error generating reply: {str(e)}"})


@app.errorhandler(404)
def not_found(e):
    return "<h3>404 - Page not found</h3>", 404


# =====================================================
# 6️⃣ Run Flask App
# =====================================================
if __name__ == '__main__':
    print("🚀 Flask started successfully.")
    app.run(port=5000, debug=True)
