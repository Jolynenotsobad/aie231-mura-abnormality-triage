---
title: MURA Abnormality Triage
emoji: 🦴
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
---

# MURA Abnormality Triage (AIE231 Course Project)

Interactive musculoskeletal X-ray abnormality triage web demo powered by our **fine-tuned ResNet-50 (`conv5`)** quantized to **TFLite FP16** (`45.9 MB`, 4.6× smaller than the `210.7 MB` training checkpoint), running directly in the browser via TensorFlow.js TFLite WebAssembly.

- **GitHub Repository:** [Jolynenotsobad/aie231-mura-abnormality-triage](https://github.com/Jolynenotsobad/aie231-mura-abnormality-triage)
- **Operating Threshold:** `0.45` (adjustable via slider)
- **Disclaimer:** Course project demo (AIE231, Alamein International University). **Not a medical device** — do not use for clinical diagnosis.
