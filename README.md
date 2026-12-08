<div align="center">

# CottonVision AI

### Intelligent Cotton Species Detection Using YOLO11n

![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO-11n-7132F5?style=for-the-badge)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Agriculture](https://img.shields.io/badge/Domain-Agriculture-166534?style=for-the-badge)

**Bringing Artificial Intelligence to Precision Agriculture**

</div>

---

## Project Overview

CottonVision AI is an experimental computer vision application
that detects four cultivated cotton species using YOLO11n.

Originally developed during an AI internship at Indian Servers,
the project was enhanced with a reusable inference pipeline,
interactive Streamlit dashboard, duplicate detection suppression
and historical model performance analysis.

![Home Page](screenshots/home.png)

## Key Features

- Multi-class cotton species detection
- Interactive image upload and prediction
- Adjustable confidence threshold
- Color-coded bounding box visualization
- Class-agnostic Non-Maximum Suppression
- Species-wise detection statistics
- Downloadable prediction images
- Historical model performance dashboard
- Interactive cotton species guide

## Supported Cotton Species

| Class ID | Scientific Name | Common Name |
|:---:|---|---|
| 0 | Gossypium arboreum | Tree Cotton |
| 1 | Gossypium barbadense | Extra-Long Staple Cotton |
| 2 | Gossypium herbaceum | Levant Cotton |
| 3 | Gossypium hirsutum | Upland Cotton |

## System Architecture

```mermaid
flowchart TD
    A[Input Image] --> B[Image Preprocessing]
    B --> C[YOLO11n Detection]
    C --> D[Confidence Filtering]
    D --> E[Class-Agnostic NMS]
    E --> F[Species Predictions]
    F --> G[Bounding Box Visualization]
    F --> H[Detection Statistics]
    G --> I[Streamlit Dashboard]
    H --> I
    I --> J[Download Results]
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| YOLO11n | Object detection |
| PyTorch | Deep learning framework |
| Ultralytics | Training and inference |
| Streamlit | Interactive frontend |
| Pillow | Image processing |
| Pandas | Data analysis |
| Matplotlib | Performance visualization |
| Google Colab | Original model training |

## Model Configuration

| Parameter | Value |
|---|---|
| Architecture | YOLO11n |
| Task | Object Detection |
| Number of Classes | 4 |
| Training Epochs | 100 |
| Image Resolution | 640 x 640 |
| Batch Size | 55 |
| Model Parameters | 2,590,620 |
| Default Confidence | 0.25 |
| Inference NMS IoU | 0.45 |

## Historical Model Performance

| Metric | Score |
|---|---:|
| Precision | 70.82% |
| Recall | 46.93% |
| mAP@50 | 60.03% |
| mAP@50-95 | 43.61% |

> These metrics were recovered from the original model checkpoint.
> They represent historical validation performance, not independent
> test-set results or classification accuracy.

### Training Metrics

![Training Metrics](results/training_metrics.png)

### Training and Validation Loss

![Training Losses](results/training_losses.png)

## Application Screenshots

### Species Detection

![Detection Interface](screenshots/detection.png)

### Prediction Results

![Prediction Results](screenshots/prediction.png)

### Model Performance Dashboard

![Performance Dashboard](screenshots/model_performance_dashboard.png)

### Cotton Species Guide

![Species Guide](screenshots/species.png)

## Project Structure

```text
CottonVision-AI/
|
|-- .streamlit/
|   `-- config.toml
|-- screenshots/
|-- results/
|   |-- model_metadata.json
|   |-- training_results.csv
|   |-- training_metrics.png
|   `-- training_losses.png
|-- src/
|   |-- predict.py
|   |-- analyze_training.py
|   `-- test_prediction.py
|-- app.py
|-- requirements.txt
|-- .gitignore
`-- README.md
```

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Sambangi-Asha/CottonVision-AI.git
cd CottonVision-AI
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Model Weights

Create a model directory and place an authorized,
compatible YOLO11 detection checkpoint at:

```text
model/asha.pt
```

The checkpoint must follow the four-class mapping documented above.

The original weights are excluded because redistribution
permissions have not been verified.

### 5. Launch the Application

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

Prediction functionality requires compatible model weights.
The historical performance dashboard uses the included training data.

## Dataset and Training

The original internship model was trained using a pre-annotated
cotton image dataset reported to have been sourced from Roboflow.

The original dataset is currently unavailable. Training history,
configuration and validation metrics were recovered from the
existing model checkpoint.

The original dataset and trained weights are not distributed
with this repository.

## Potential Applications

- Precision agriculture
- AI-assisted crop inspection
- Cotton species identification
- Agricultural computer vision research
- Smart farming prototypes

## Limitations

- Independent test-set evaluation has not been performed.
- Historical recall indicates missed detections remain a concern.
- Training curves suggest possible overfitting.
- Class-agnostic NMS may suppress overlapping objects.
- Botanical identification may require additional plant characteristics.
- Original dataset licensing remains unverified.

This application is intended for educational and research
demonstration, not production agricultural decision-making.

## Future Enhancements

- Develop a verified cotton species dataset.
- Improve annotation quality and class balance.
- Retrain and independently evaluate the model.
- Improve detection recall and generalization.
- Explore real-time video detection.
- Optimize inference for agricultural edge devices.

## Developer

**Sambangi Asha Jyothi**

B.Tech - Artificial Intelligence and Data Science

Seshadri Rao Gudlavalleru Engineering College

[![GitHub](https://img.shields.io/badge/GitHub-Sambangi--Asha-181717?style=for-the-badge&logo=github)](https://github.com/Sambangi-Asha)

## Acknowledgements

- Indian Servers - AI Internship
- Sai Satish - Internship Mentorship
- Ultralytics - YOLO Framework
- Streamlit - Application Framework

---

<div align="center">

**Developed by Sambangi Asha Jyothi**

Exploring the intersection of Artificial Intelligence and Agriculture.

</div>
