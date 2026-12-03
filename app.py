"""
Solar Panel Detection System - Web Application
AI-Based Satellite Solar Panel Detection & Quantification System

Run: python app.py
Visit: http://localhost:5000
"""

from flask import Flask, request, jsonify, send_file, send_from_directory
import os
import sys
import uuid
import base64
from pathlib import Path
from datetime import datetime
import json
import traceback

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

app = Flask(__name__, static_folder="static", static_url_path="/static")

# ============================================================================
# GLOBALS - Lazy loaded
# ============================================================================
_pipeline = None
_detection_history = []  # In-memory history (lightweight for mini project)

BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "data" / "input" / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
OVERLAY_DIR = OUTPUT_DIR / "overlays"
RESULTS_DIR = OUTPUT_DIR / "results"
MODEL_PATH = BASE_DIR / "models" / "yolov8_solar" / "weights" / "best.pt"
CONFIG_PATH = BASE_DIR / "configs" / "config.yaml"


def _ensure_dirs():
    """Create required directories."""
    for d in [UPLOAD_DIR, OVERLAY_DIR, RESULTS_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def get_pipeline():
    """Lazy-load the analysis pipeline (loads model only once)."""
    global _pipeline
    if _pipeline is None:
        from main_pipeline import SolarAnalysisPipeline
        _pipeline = SolarAnalysisPipeline(config_path=str(CONFIG_PATH))
        print("[*] Pipeline loaded successfully")
    return _pipeline


def image_to_base64(image_path: str) -> str:
    """Convert image file to base64 data URI for frontend display."""
    path = Path(image_path)
    if not path.exists():
        return ""
    ext = path.suffix.lower()
    mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
            "tif": "image/tiff", "tiff": "image/tiff"}.get(ext.lstrip("."), "image/jpeg")
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{data}"


# ============================================================================
# STATIC ROUTES
# ============================================================================

@app.route("/")
def index():
    """Serve the main dashboard."""
    return send_from_directory("static", "index.html")


@app.route("/overlays/<path:filename>")
def serve_overlay(filename):
    """Serve overlay images."""
    return send_from_directory(str(OVERLAY_DIR), filename)


# ============================================================================
# API ROUTES
# ============================================================================

@app.route("/api/status", methods=["GET"])
def api_status():
    """Check system status and model availability."""
    model_exists = MODEL_PATH.exists()
    model_size_mb = round(MODEL_PATH.stat().st_size / (1024 * 1024), 1) if model_exists else 0
    return jsonify({
        "status": "ready" if model_exists else "model_missing",
        "model_path": str(MODEL_PATH),
        "model_exists": model_exists,
        "model_size_mb": model_size_mb,
        "pipeline_loaded": _pipeline is not None,
        "satellite_fetcher": True,
        "timestamp": datetime.now().isoformat()
    })


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    """
    Main analysis endpoint.
    Accepts either:
      - Form data with lat/lon and optional image file upload
      - JSON with lat/lon and image_path
    Returns full detection results as JSON.
    """
    try:
        # Parse input
        lat = None
        lon = None
        image_file = None
        sample_id = None

        if request.content_type and "multipart/form-data" in request.content_type:
            lat = request.form.get("lat", type=float)
            lon = request.form.get("lon", type=float)
            sample_id = request.form.get("sample_id", "").strip()
            image_file = request.files.get("image")
        elif request.is_json:
            data = request.get_json()
            lat = data.get("lat")
            lon = data.get("lon")
            sample_id = data.get("sample_id", "")
            # image_path not supported in JSON mode for now
        else:
            return jsonify({"error": "Unsupported content type"}), 400

        # Generate sample_id if not provided
        if not sample_id:
            sample_id = f"S{datetime.now().strftime('%H%M%S')}"

        # Validate coordinates
        if lat is None or lon is None:
            return jsonify({"error": "Latitude and longitude are required"}), 400

        if not (-90 <= lat <= 90) or not (-180 <= lon <= 180):
            return jsonify({"error": "Invalid coordinates. Lat: -90 to 90, Lon: -180 to 180"}), 400

        _ensure_dirs()
        image_path = None
        image_source = "ESRI_SATELLITE"

        # Handle uploaded image
        if image_file and image_file.filename:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            ext = Path(image_file.filename).suffix or ".jpg"
            image_path = str(UPLOAD_DIR / f"{sample_id}_{ts}{ext}")
            image_file.save(image_path)
            image_source = "USER_UPLOAD"
        else:
            # Auto-fetch from ESRI satellite (free, no API key)
            try:
                from satellite_fetcher import create_satellite_fetcher
                fetcher = create_satellite_fetcher("esri")
                img_array, metadata = fetcher.fetch_image(
                    lat=lat, lon=lon, zoom=19, width=1024, height=1024
                )
                from PIL import Image
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                image_path = str(UPLOAD_DIR / f"{sample_id}_esri_{ts}.jpg")
                Image.fromarray(img_array).save(image_path, "JPEG", quality=95)
                image_source = "ESRI_SATELLITE"
            except Exception as e:
                return jsonify({
                    "error": f"Failed to fetch satellite image: {str(e)}. Please upload an image.",
                    "hint": "Try uploading a satellite/aerial image manually."
                }), 400

        # Run analysis pipeline
        pipe = get_pipeline()
        result = pipe.analyze_single_site(
            sample_id=sample_id,
            lat=lat,
            lon=lon,
            image_path=image_path,
            verify_with_satellite=False
        )

        # Add source info
        if "image_metadata" in result:
            result["image_metadata"]["source"] = image_source

        # Generate base64 images for frontend
        result["input_image_b64"] = image_to_base64(image_path)

        overlay_path = result.get("bbox_or_mask")
        if overlay_path and Path(overlay_path).exists():
            result["overlay_image_b64"] = image_to_base64(overlay_path)
            result["overlay_filename"] = Path(overlay_path).name
        else:
            result["overlay_image_b64"] = result["input_image_b64"]
            result["overlay_filename"] = None

        # Save result JSON
        result_file = RESULTS_DIR / f"{sample_id}_result.json"
        # Create a serializable copy (remove base64 for file storage)
        save_result = {k: v for k, v in result.items()
                       if k not in ("input_image_b64", "overlay_image_b64")}
        with open(result_file, "w", encoding="utf-8") as f:
            json.dump(save_result, f, indent=2, default=str, ensure_ascii=False)

        # Add to history
        history_entry = {
            "id": str(uuid.uuid4())[:8],
            "sample_id": sample_id,
            "lat": lat,
            "lon": lon,
            "has_solar": result.get("has_solar", False),
            "panel_count": result.get("panel_count_est", 0),
            "confidence": result.get("confidence", 0),
            "area_sqm": result.get("pv_area_sqm_est", 0),
            "qc_status": result.get("qc_status", "UNKNOWN"),
            "timestamp": datetime.now().isoformat(),
            "image_source": image_source
        }
        _detection_history.insert(0, history_entry)
        # Keep only last 50 results
        if len(_detection_history) > 50:
            _detection_history.pop()

        return jsonify(result)

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/history", methods=["GET"])
def api_history():
    """Return detection history."""
    return jsonify(_detection_history)


@app.route("/api/download/<sample_id>", methods=["GET"])
def api_download(sample_id):
    """Download result JSON for a specific sample."""
    result_file = RESULTS_DIR / f"{sample_id}_result.json"
    if result_file.exists():
        return send_file(str(result_file), mimetype="application/json",
                         as_attachment=True, download_name=f"{sample_id}_result.json")
    return jsonify({"error": "Result not found"}), 404


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("AI-Based Solar Panel Detection & Quantification System")
    print("=" * 60)
    print()

    _ensure_dirs()

    # Check model
    if MODEL_PATH.exists():
        size_mb = round(MODEL_PATH.stat().st_size / (1024 * 1024), 1)
        print(f"[*] YOLOv8 model found: {MODEL_PATH.name} ({size_mb} MB)")
    else:
        print(f"[!] Model not found at: {MODEL_PATH}")
        print("  Place your trained model at the path above.")

    print()
    print("Starting web server...")
    print("-> Open: http://localhost:5000")
    print()
    print("Press CTRL+C to stop")
    print()

    app.run(debug=False, host="0.0.0.0", port=5000)
