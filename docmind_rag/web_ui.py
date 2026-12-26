"""Serves the SmartDoc page from Flask, so no PHP or XAMPP is needed."""
import os
import uuid

from flask import jsonify, request, send_from_directory
from werkzeug.utils import secure_filename

_HERE = os.path.dirname(os.path.abspath(__file__))
UI_DIR = os.path.join(_HERE, "ui")
UPLOAD_DIR = os.path.join(os.path.dirname(_HERE), "uploads")


def register_ui(app):
    @app.route("/")
    def home():
        return send_from_directory(UI_DIR, "index.html")

    @app.route("/upload", methods=["POST"])
    def upload():
        f = request.files.get("pdf")
        if not f or not f.filename.lower().endswith(".pdf"):
            return jsonify(error="Choose a PDF file."), 400
        if f.stream.read(5) != b"%PDF-":
            return jsonify(error="That file is not a valid PDF."), 400
        f.stream.seek(0)
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        name = secure_filename(f.filename) or "document.pdf"
        path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex[:8]}_{name}")
        f.save(path)
        return jsonify(pdf_path=path)
