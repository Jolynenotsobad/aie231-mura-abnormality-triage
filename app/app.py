"""
app.py — Gradio demo application for MURA abnormality triage.

Upload an X-ray image and get a prediction (Normal / Abnormal) with the
probability of each class. Uses predict_single() from src/predict.py.

Usage (from the repo root):
    python app/app.py --model models/final_model.keras --threshold 0.45

Authors: Team — Evaluation & Deployment Engineer work package.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import gradio as gr

# allow "python app/app.py" from the repo root
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.predict import load_model, predict_single  # noqa: E402

NOTE = "Course project demo (AIE231). Not a medical device, do not use it for diagnosis."


def make_predict_fn(model_path: str, config_path: str):
    """Return the function the interface calls for each image."""

    def predict(image_path, threshold):
        if not image_path:
            raise gr.Error("Please upload an X-ray image first.")
        start = time.perf_counter()
        try:
            result = predict_single(image_path, model_path, config_path, threshold)
        except Exception as exc:
            raise gr.Error(f"Could not process this image: {exc}")
        ms = (time.perf_counter() - start) * 1000

        p = result["prob_abnormal"]
        text = (
            f"### {result['class_name']}\n"
            f"P(abnormal) = {p:.3f}, threshold = {threshold:.2f}, time = {ms:.0f} ms"
        )
        return text, {"Abnormal": p, "Normal": 1 - p}

    return predict


def build_app(model_path: str, config_path: str = "configs/base.yaml", threshold: float = 0.45):
    """Build the Gradio interface."""
    with gr.Blocks(title="MURA Abnormality Triage") as demo:
        gr.Markdown("# MURA Abnormality Triage\nUpload an upper-limb X-ray "
                    "(elbow, finger, forearm, hand, humerus, shoulder or wrist).")
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="filepath", label="X-ray image")
                thr = gr.Slider(0.05, 0.95, value=threshold, step=0.05, label="Decision threshold",
                                info="Lower = catches more abnormal images but gives more false alarms")
                button = gr.Button("Predict", variant="primary")
            with gr.Column():
                text = gr.Markdown()
                # no heading: it shows the bigger probability, not the decision at the threshold
                import inspect

                label_kwargs = {"label": "Probabilities"}
                if "show_heading" in inspect.signature(gr.Label.__init__).parameters:
                    label_kwargs["show_heading"] = False
                probs = gr.Label(**label_kwargs)
        gr.Markdown(NOTE)
        button.click(make_predict_fn(model_path, config_path), inputs=[image, thr], outputs=[text, probs])
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="MURA triage demo")
    parser.add_argument("--model", type=str, default="models/final_model.keras")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--share", action="store_true", help="public link, needed on Colab")
    args = parser.parse_args()

    load_model(args.model)  # load once at the start so the first prediction is not slow
    build_app(args.model, args.config, args.threshold).launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
