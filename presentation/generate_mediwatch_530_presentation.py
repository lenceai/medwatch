#!/usr/bin/env python3
"""
MediWatch 5.3.0 Presentation Generator (v1.0)

README (How to use):
- Purpose: Generate a concise, 20-slide PowerPoint deck for MediWatch v5.3.0.
- Usage:
    python generate_mediwatch_530_presentation.py
- Output:
    Creates 'MediWatch_5.3.0_Presentation.pptx' in the same directory as this script.
- Requirements:
    python-pptx

Notes:
- Slides are intentionally simple (title + key bullet points) to keep the deck clear.
- Content is synthesized from 5.3.0 docs: README, flowchart, and detailed docs.
"""

from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor


def create_presentation() -> Presentation:
    prs = Presentation()
    return prs


def add_title_slide(prs: Presentation, title: str, subtitle: str = "") -> None:
    slide_layout = prs.slide_layouts[0]  # Title slide
    slide = prs.slides.add_slide(slide_layout)
    slide.shapes.title.text = title
    if subtitle:
        slide.placeholders[1].text = subtitle


def add_bullet_slide(
    prs: Presentation,
    title: str,
    bullets: list,
    font_size_pt: int = 24,
    color: RGBColor = RGBColor(0, 0, 0),
) -> None:
    slide_layout = prs.slide_layouts[1]  # Title and Content
    slide = prs.slides.add_slide(slide_layout)
    slide.shapes.title.text = title

    body_shape = slide.shapes.placeholders[1]
    tf = body_shape.text_frame
    tf.clear()

    for i, bullet in enumerate(bullets):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = bullet
        p.level = 0
        p.font.size = Pt(font_size_pt)
        p.font.color.rgb = color


def build_slides(prs: Presentation) -> None:
    # 1. Title
    add_title_slide(
        prs,
        title="MediWatch Pipeline v5.3.0",
        subtitle="Interactive Hospital Readmission Prediction (Simple Overview)",
    )

    # 2. What's New in 5.3.0
    add_bullet_slide(
        prs,
        "What's New in 5.3.0",
        [
            "Web interface (Flask) with REST API",
            "Walkthrough Jupyter notebook",
            "Minor training speed improvement (~12%)",
            "Maintains 5.2.0 accuracy and reliability",
        ],
    )

    # 3. Standardized Pipeline (Overview)
    add_bullet_slide(
        prs,
        "Standardized Pipeline",
        [
            "Download → Data Eng → Feature → Training → Inference → Drift",
            "Clear outputs and validations at each step",
            "Consistent logging and error handling",
        ],
    )

    # 4. Web Interface (Overview)
    add_bullet_slide(
        prs,
        "Web Interface (Flask)",
        [
            "Clean, responsive UI for clinicians",
            "Instant predictions with risk score and confidence",
            "Auto-loads trained model and feature set",
        ],
    )

    # 5. REST API Endpoints
    add_bullet_slide(
        prs,
        "REST API Endpoints",
        [
            "GET /api/status — model + system status",
            "POST /api/predict — submit patient features",
            "GET /api/features — required features & descriptions",
        ],
    )

    # 6. Walkthrough Notebook
    add_bullet_slide(
        prs,
        "Walkthrough Notebook",
        [
            "Data download & validation",
            "Data engineering and feature creation",
            "Training, inference, and drift demos",
        ],
    )

    # 7. Download Stage
    add_bullet_slide(
        prs,
        "Download Stage",
        [
            "Fetch and validate dataset",
            "Schema checks and file readiness",
            "Outputs: validated diabetic_data.csv",
        ],
    )

    # 8. Data Engineering
    add_bullet_slide(
        prs,
        "Data Engineering",
        [
            "Quality checks, cleaning, preprocessing",
            "Generates drift/synthetic data (optional)",
            "Outputs: dia_eng_data.csv, reports",
        ],
    )

    # 9. Feature Pipeline
    add_bullet_slide(
        prs,
        "Feature Pipeline",
        [
            "Parallel processing for speed",
            "Train/validation/test splits and scaler",
            "Outputs: train.csv, validation.csv, test.csv, scaler",
        ],
    )

    # 10. Training Pipeline
    add_bullet_slide(
        prs,
        "Training Pipeline",
        [
            "Advanced HPO (Optuna/Ray-ready)",
            "Model selection & evaluation",
            "Outputs: best_model.joblib, metrics, plots",
        ],
    )

    # 11. Inference Pipeline
    add_bullet_slide(
        prs,
        "Inference Pipeline",
        [
            "Batch + real-time predictions",
            "Caching, probability calibration, thresholding",
            "Outputs: predictions, reports, plots",
        ],
    )

    # 12. Improved Inference (5.3.0)
    add_bullet_slide(
        prs,
        "Improved Inference (5.3.0)",
        [
            "Single optimal threshold from metadata",
            "Comprehensive evaluation reports",
            "ROC/PR curves, confusion matrix, distributions",
        ],
    )

    # 13. Drift Detection & Monitoring
    add_bullet_slide(
        prs,
        "Drift Detection & Monitoring",
        [
            "Covariate & concept drift methods",
            "Real-time monitoring and alerts",
            "Automated retraining triggers",
        ],
    )

    # 14. Retraining Pipeline
    add_bullet_slide(
        prs,
        "Retraining Pipeline",
        [
            "Align drift features to original model",
            "Retrain and compare with baseline",
            "Select best model for deployment",
        ],
    )

    # 15. Performance Benchmarks (v5.3.0)
    add_bullet_slide(
        prs,
        "Performance Benchmarks (v5.3.0)",
        [
            "Training: 4.8 → 4.2 minutes (~12% faster)",
            "Memory: ~4.1 GB (no change)",
            "Inference: 625 req/s (no change)",
            "Web UI response: ~150 ms",
        ],
    )

    # 16. Production Architecture
    add_bullet_slide(
        prs,
        "Production Architecture",
        [
            "Services: Flask + Gunicorn, MLflow, monitoring",
            "Containers & cloud-ready (Docker/K8s)",
            "Metrics, logging, alerts",
        ],
    )

    # 17. Technology Stack (v5.3.0)
    add_bullet_slide(
        prs,
        "Technology Stack (v5.3.0)",
        [
            "ML: scikit-learn, XGBoost",
            "Data: pandas, NumPy; optional Polars/Arrow",
            "MLOps: ZenML, MLflow; Monitoring: Prometheus/Grafana",
        ],
    )

    # 18. Directory Structure (condensed)
    add_bullet_slide(
        prs,
        "Directory Structure (5.3.0)",
        [
            "zen_main.py, training_pipeline.py, inference_pipeline.py",
            "web_interface.py, improved_inference_pipeline.py",
            "output/: data, features, models, logs",
        ],
    )

    # 19. Usage (Quick Start)
    add_bullet_slide(
        prs,
        "Usage (Quick Start)",
        [
            "zenml login --local",
            "Run: python zen_main.py",
            "Web UI: python web_interface.py (http://localhost:8080)",
        ],
    )

    # 20. Summary & Next Steps
    add_bullet_slide(
        prs,
        "Summary & Next Steps",
        [
            "5.3.0 = interactive UI + REST API + notebook",
            "Stable accuracy; faster training; production-ready",
            "Roadmap: batch uploads, auth, model versioning",
        ],
    )


def main() -> int:
    prs = create_presentation()
    build_slides(prs)
    out_path = Path(__file__).parent / "MediWatch_5.3.0_Presentation.pptx"
    prs.save(str(out_path))
    print(f"✅ Generated: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
