\# 🌱 CottonVision AI



\### Intelligent Cotton Species Detection Using YOLO11



!\[Python](https://img.shields.io/badge/Python-3.13-blue?logo=python)

!\[YOLO](https://img.shields.io/badge/YOLO-11n-purple)

!\[PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange?logo=pytorch)

!\[Streamlit](https://img.shields.io/badge/Streamlit-Application-red?logo=streamlit)

!\[Domain](https://img.shields.io/badge/Domain-Agriculture-green)

!\[Status](https://img.shields.io/badge/Status-Experimental-yellow)



\## 📌 Project Overview



CottonVision AI is a computer vision application designed to detect and classify four cultivated cotton species using the YOLO11n object detection architecture.



Originally developed during an AI internship at Indian Servers, the project has been enhanced with a reusable inference pipeline, duplicate detection suppression, interactive Streamlit interface and historical model performance dashboard.



\## 🎯 Objectives



\- Automate cotton species detection from images.

\- Explore deep learning applications in precision agriculture.

\- Visualize predictions using color-coded bounding boxes.

\- Provide an interactive interface for agricultural image analysis.

\- Analyze historical model performance and training behavior.



\## 🌿 Supported Cotton Species



| Class ID | Scientific Name | Common Name |

|---|---|---|

| 0 | Gossypium arboreum | Tree Cotton |

| 1 | Gossypium barbadense | Extra-Long Staple Cotton |

| 2 | Gossypium herbaceum | Levant Cotton |

| 3 | Gossypium hirsutum | Upland Cotton |



\## ✨ Key Features



\- Multi-class cotton species detection

\- Interactive image upload

\- Adjustable confidence threshold

\- Color-coded bounding boxes

\- Class-agnostic Non-Maximum Suppression

\- Species-wise detection statistics

\- Individual prediction confidence scores

\- Downloadable prediction images

\- Historical training performance dashboard

\- Cotton species information guide



\## 🏗️ System Architecture



```mermaid

flowchart TD

&#x20;   A\[Image Upload] --> B\[Image Preprocessing]

&#x20;   B --> C\[YOLO11n Object Detection]

&#x20;   C --> D\[Confidence Filtering]

&#x20;   D --> E\[Class-Agnostic NMS]

&#x20;   E --> F\[Species Predictions]

&#x20;   F --> G\[Bounding Box Visualization]

&#x20;   F --> H\[Detection Statistics]

&#x20;   G --> I\[Streamlit Interface]

&#x20;   H --> I

&#x20;   I --> J\[Download Results]

```



\## 🛠️ Technology Stack



| Technology | Purpose |

|---|---|

| Python | Application development |

| YOLO11n | Object detection |

| PyTorch | Deep learning framework |

| Ultralytics | Model training and inference |

| Streamlit | Interactive frontend |

| Pillow | Image processing and annotations |

| Pandas | Training and prediction data analysis |

| Matplotlib | Performance visualization |

| Google Colab | Original model training |



\## 📊 Model Configuration



| Parameter | Configuration |

|---|---|

| Architecture | YOLO11n |

| Task | Object Detection |

| Number of Classes | 4 |

| Training Epochs | 100 |

| Image Resolution | 640 × 640 |

| Batch Size | 55 |

| Model Parameters | 2,590,620 |

| Default Confidence Threshold | 0.25 |

| NMS IoU Threshold | 0.45 |



\## 📈 Historical Model Performance



| Evaluation Metric | Score |

|---|---:|

| Precision | 70.82% |

| Recall | 46.93% |

| mAP@50 | 60.03% |

| mAP@50–95 | 43.61% |



These metrics were recovered directly from the original trained model checkpoint. They represent historical validation performance, not independent test-set evaluation.



\### Training Performance



!\[Training Metrics](results/training\_metrics.png)



\### Training and Validation Loss



!\[Training Losses](results/training\_losses.png)



\## 🖥️ Application Screenshots



\### Home Page



!\[Home Page](screenshots/home.png)



\### Cotton Species Detection



!\[Detection Interface](screenshots/detection.png)



\### Prediction Results



!\[Prediction Results](screenshots/prediction.png)



\### Model Performance Dashboard



!\[Performance Dashboard](screenshots/model\_performance\_dashboard.png)



\### Cotton Species Guide



!\[Species Guide](screenshots/species.png)



\## 📁 Project Structure



```text

CottonVision-AI/

│

├── .streamlit/

│   └── config.toml

├── screenshots/

├── results/

│   ├── model\_metadata.json

│   ├── training\_results.csv

│   ├── training\_metrics.png

│   └── training\_losses.png

├── src/

│   ├── predict.py

│   ├── analyze\_training.py

│   ├── original\_predict.py

│   └── test\_prediction.py

├── app.py

├── requirements.txt

├── .gitignore

└── README.md

```



\## 🚀 Local Installation



\### 1. Clone the repository



```bash

git clone https://github.com/Sambangi-Asha/CottonVision-AI.git

cd CottonVision-AI

```



\### 2. Create a virtual environment



```powershell

python -m venv .venv

.venv\\Scripts\\activate

```



\### 3. Install dependencies



```bash

pip install -r requirements.txt

```



\### 4. Configure model weights



Create a `model` directory and place an authorized, compatible YOLO11 detection checkpoint at:



```text

model/asha.pt

```



The checkpoint must use the four class IDs specified above.



The original trained weights are not distributed in this repository because redistribution permissions have not been verified.



\### 5. Run the application



```bash

python -m streamlit run app.py

```



Open `http://localhost:8501` in your browser.



The detection functionality requires compatible model weights. The historical performance dashboard can be explored without them.



\## 🔬 Dataset and Training



The original internship model was trained using a pre-annotated cotton image dataset reported to have been sourced from Roboflow.



The original dataset link is currently unavailable. Training history and configuration were recovered from the existing model checkpoint.



The dataset and original model weights are not included in this repository.



\## 🌍 Potential Applications



\- Precision agriculture

\- AI-assisted crop inspection

\- Cotton species identification

\- Agricultural computer vision research

\- Smart farming prototypes



\## ⚠️ Limitations



\- Independent test-set evaluation has not been performed.

\- Historical recall indicates missed detections remain a concern.

\- Training curves suggest possible overfitting.

\- Class-agnostic NMS may suppress genuinely overlapping objects.

\- Botanical species identification may require additional plant characteristics.

\- Original dataset provenance and model redistribution permissions require further verification.



This project is intended for educational and research demonstration, not production agricultural decision-making.



\## 🔮 Future Enhancements



\- Recover or develop a verified cotton dataset.

\- Improve annotation quality and class balance.

\- Retrain and independently evaluate the model.

\- Improve detection recall and generalization.

\- Explore real-time video detection.

\- Optimize inference for agricultural edge devices.



\## 👩‍💻 Developer



\*\*Sambangi Asha Jyothi\*\*



B.Tech — Artificial Intelligence and Data Science  

Seshadri Rao Gudlavaller

