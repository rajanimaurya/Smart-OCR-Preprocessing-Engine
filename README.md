# 🧠 Smart OCR Preprocessing Engine

### *High-Quality, Fully Automated Preprocessing Pipeline for OCR Systems*

![LinkedIn](https://img.shields.io/badge/LinkedIn-RajaniMaurya-blue?style=flat-square\&logo=linkedin\&link=https://www.linkedin.com/in/rajanimaurya01)

---

## 🚀 Overview

The **Smart OCR Preprocessing Engine** is a high-performance, modular, and industry-aligned preprocessing pipeline designed to enhance OCR accuracy across a wide spectrum of real-world document types.

Think of it as your OCR system’s personal stylist—cleaning, smoothing, sharpening, de-noising, de-skewing—**all automatically**, with zero manual tuning.

From **scanned newspapers** to **blurry mobile captures**, this engine ensures that the downstream OCR model receives data that is:

* Clean
* Consistent
* Sharp
* Layout-aware

This pipeline is engineered for both **researchers** and **production-grade deployments**—built with simplicity, transparency, and rock-solid reliability.

---

## 🎯 Key Capabilities

### 🔍 1. Intelligent Preprocessing

Automatically detects and applies the right set of enhancements:

* Noise removal
* Binarization
* Auto-cropping
* Contrast boosting
* Deskewing
* Line and edge enhancement
* Morphological refinement

> *No settings. No options. No confusion. The pipeline decides what the image needs.*

---

### 📊 2. Quality Metadata Generation

For every preprocessed image, the engine generates an accompanying:

* **Quality report (`_quality_info.txt`)**

  * Blurriness score
  * Noise estimation
  * Skew angle
  * Edge density
  * Contrast index

This ensures traceability and transparency for industrial and research workflows.

---

### 🧩 3. Modular Architecture

You can plug-in or remove modules without breaking anything.
A future OCR pipeline (PaddleOCR, Tesseract, LLaMA-Vision, TROCR, etc.) can integrate smoothly.

---

### 🐳 4. Docker-First Deployment

Clean containerization ensures:

* No dependency mess
* Reproducible experiments
* Zero-pain production deployment

Run anywhere: Linux, Windows, WSL, cloud, cluster.

---

## 🗂 Project Structure

```
.
├── data
│   └── input_images
│       └── test2.jpeg
├── dockerfile
├── output
│   └── preprocessed_images
│       ├── n1_quality_info.txt
│       ├── news11.png
│       └── pro_page_1.png
├── preprocessing_pipeline.py
├── requirements.txt
└── run_docker.sh
```

---

## 🛠 Installation

### **Option 1: Python (Direct Run)**

```bash
pip install -r requirements.txt
python preprocessing_pipeline.py --input data/input_images --output output/preprocessed_images
```

---

### **Option 2: Docker (Recommended)**

Build the container:

```bash
docker build -t smart-ocr-preprocessor .
```

Run the pipeline:

```bash
./run_docker.sh
```

---

## 📥 Input Requirements

* Formats: `.jpeg`, `.jpg`, `.png`, `.tiff`, `.webp`
* Resolutions: Any
* Multi-resolution, noisy, blurry, skewed scans supported

Just drop your images in:

```
data/input_images/
```

---

## 📤 Output Format

Each image produces:

* A **cleaned, high-contrast, de-skewed image**
* A **quality metrics file**

Example:

```
example_image.png
example_image_quality_info.txt
```

---

## 🔮 Vision & Long-Term Direction

This project is designed as **Phase-1** of a larger plan:

* PaddleOCR + Tesseract hybrid OCR
* LLaMA-Vision / GPT-4o based cleanup
* Layout detection
* Table and form structure preservation
* Intelligent enhancement workflows

This repository acts as the **preprocessing foundation** for your full-scale **Smart OCR Engine**.

---

## 🤝 Contributing

Contributions are welcome—fork, enhance, polish, innovate.

---

## 🧾 License

This project is licensed under the **Apache License 2.0**.
Industry safe. Patent safe. Open-source friendly.

---

## 👤 Author

**Rajani Maurya**
AI | OCR | NLP | Pattern Recognition
GitHub: rajanimaurya
Medium: @rajanimauryalu09
LinkedIn: [https://www.linkedin.com/in/rajanimaurya01](https://www.linkedin.com/in/rajanimaurya01)

---

## ⭐ Show Support

If this project helps you—even a little—
**please star the repo on GitHub!**
It boosts visibility and motivates future enhancements.

---
