<h1 align="center">🧠 EmotiSense</h1> <p align="center"> <i>AI-powered Mental Health & Emotion Detection App</i><br> <b>Developed by: Prabhat Kale (B3-44, CSE-AIML)</b> </p> <p align="center"> <img src="https://img.shields.io/badge/Framework-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" /> <img src="https://img.shields.io/badge/Python-3.13-blue?style=for-the-badge&logo=python&logoColor=white" /> <img src="https://img.shields.io/badge/ML%20Model-Ready-green?style=for-the-badge&logo=scikit-learn&logoColor=white" /> <img src="https://img.shields.io/badge/Status-Active-success?style=for-the-badge" /> </p>

## 🌈 Overview

**EmotiSense** is a smart and interactive **mental health detection app** that uses **Machine Learning** to understand human emotions from text.  
It detects feelings such as **joy, sadness, anger, fear, love, and surprise**, displaying a clear emotional summary with confidence scores, visualizations, and insights.

The goal: make technology **emotionally intelligent**, simple, and accessible.

---

## ✨ Features

✅ **Real-time Emotion Detection** — type any text and get instant emotion prediction  
📊 **Confidence & Probability Analysis** — detailed emotion breakdown via pie charts  
🧭 **3D Emotion Space Mapping** — visual emotional relationships in 3D  
💾 **Save & Download Results** — export your prediction history as CSV  
🕒 **Recent Predictions Panel** — keeps track of your latest analyses  
📋 **Copy/Share Results** — one-click sharing or copying of predictions  
💅 **Modern UI** — gradient backgrounds, soft shadows, smooth animations  
🧠 **AI Insights & Recommendations** — emotion-aware suggestions for user well-being  

---

## 🧠 Tech Stack

| Technology | Purpose |
|-------------|----------|
| **Python (3.13+)** | Core programming language |
| **Streamlit** | Interactive web interface |
| **Scikit-learn** | Machine learning model |
| **Joblib** | Model serialization |
| **Matplotlib** | Visualization (charts, mapping) |
| **NumPy / Pandas** | Data processing |

---

## 🗂️ Folder Structure

```
EmotiSense/
├── app.py
├── mental_health_model.pkl
├── vectorizer.pkl
├── label_encoder.pkl
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Installation

### 1️⃣ Clone this Repository
```bash
git clone https://github.com/<your-username>/EmotiSense.git
cd EmotiSense
```

### 2️⃣ Create a Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate     # On Windows
# source venv/bin/activate  # On macOS/Linux
```

### 3️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

### 4️⃣ Run the App
```bash
streamlit run app.py
```

Then open the local URL (usually `http://localhost:8501`).

---

## 🧩 How It Works

1. User enters text describing feelings or thoughts.  
2. The text is converted to numerical form using a trained **TF-IDF Vectorizer**.  
3. A **trained ML model** predicts the emotional class.  
4. Results are displayed with confidence and visualization.  
5. The prediction is logged for history and export.

---

## 🎨 UI Preview (Concept)

<p align="center">
  <img src="https://github.com/<your-username>/EmotiSense/assets/preview.png" alt="EmotiSense Preview" width="80%">
</p>

> *A calm gradient interface with live emotion charts and clean typography.*

---

## 💬 Example

**Input:**  
> “I’m nervous about tomorrow, but also a bit excited.”

**Output:**  
> Predicted Emotion: **Fear 😨**  
> Confidence: **78.4%**

---

## 🔮 Future Enhancements

- 🗣️ Speech-to-Text Emotion Analysis  
- 📱 Mobile-Responsive Layout  
- 🔒 Login System with Personal Emotion Dashboard  
- 📈 Mood Trend Analytics  
- 🤝 Mental Health API Integrations

---

## 👨‍💻 Developer

**Prabhat Kale**  
📍 B3-44 | CSE (AIML) | RCOEM  
💬 _“Technology that feels is technology that heals.”_  

---

## 📜 License

This project is for **educational and research use only**.  
© 2025 **Prabhat Kale** — All Rights Reserved.


---
