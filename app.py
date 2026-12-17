import io
from pypdf import PdfReader
from docx import Document
import time
import uuid
from flask import Flask, render_template, request, jsonify
from summarizer_engine import unified_summarize, extract_keywords_with_meanings
from evaluator import evaluate_summary
from db import save_temp_keywords, fetch_temp_keywords, get_connection, init_db

app = Flask(__name__)

try:
    init_db()
except Exception as e:
    print(f"DB init warning: {e}")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/summarize", methods=["POST"])
def summarize():
    data = request.get_json()
    documents = data.get("documents", [])
    algorithm = data.get("algorithm", "mmr").lower()
    reference = data.get("reference_summary", "").strip()
    num_sentences = int(data.get("num_sentences", 4))
    session_id = data.get("session_id") or str(uuid.uuid4())

    if not documents:
        return jsonify({"error": "Please provide at least one document."}), 400

    start = time.time()
    summary = unified_summarize(documents, num_sentences=num_sentences)
    elapsed = time.time() - start

    # Extract important words + meanings, store temporarily in MySQL, then fetch
    word_meanings = extract_keywords_with_meanings(summary)
    save_temp_keywords(session_id, word_meanings)
    glossary_table = fetch_temp_keywords(session_id)

    source_text = " ".join(documents)
    if reference:
        metrics = evaluate_summary(summary, reference, source_text, elapsed)
    else:
        src_words = max(len(source_text.split()), 1)
        sum_words = len(summary.split())
        metrics = {
            "compression_ratio": round(sum_words / src_words, 4),
            "reduction_percent": round((1 - (sum_words / src_words)) * 100, 2),
            "time_seconds": round(elapsed, 3),
        }

    return jsonify({
        "session_id": session_id,
        "algorithm": "UNIFIED (BERTSum + TextRank + MMR)",
        "summary": summary,
        "glossary": glossary_table,
        "metrics": metrics,
    })

@app.route("/clear", methods=["POST"])
def clear_session():
    data = request.get_json()
    session_id = data.get("session_id")
    if session_id:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM temp_keywords WHERE session_id = %s", (session_id,))
        conn.commit()
        cursor.close()
        conn.close()
    return jsonify({"status": "cleared"})

@app.route("/extract-files", methods=["POST"])
def extract_files():
    files = request.files.getlist("files")
    extracted_docs = []

    for f in files:
        filename = f.filename.lower()
        if filename.endswith(".txt"):
            text = f.read().decode("utf-8", errors="ignore")
        elif filename.endswith(".pdf"):
            reader = PdfReader(io.BytesIO(f.read()))
            text = " ".join(page.extract_text() or "" for page in reader.pages)
        elif filename.endswith(".docx"):
            doc = Document(io.BytesIO(f.read()))
            text = " ".join(p.text for p in doc.paragraphs)
        else:
            continue

        if text.strip():
            extracted_docs.append(text.strip())

    return jsonify({"documents": extracted_docs})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=False)