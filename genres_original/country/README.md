# Music Genre Classifier

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://musicgenreclassifier-nrmheeynenqcwlxstzrxve.streamlit.app/)

An end-to-end machine learning application that classifies music tracks into **10 genres** using audio feature extraction and a trained **Convolutional Neural Network (CNN)**.

Users can upload a `.wav` audio file through an interactive Streamlit interface, listen to the uploaded track, and receive a predicted music genre.

### [Live Demo](https://musicgenreclassifier-nrmheeynenqcwlxstzrxve.streamlit.app/)

### [GitHub Repository](https://github.com/AdiyaTakhell/Music_Genre_Classifier)

---

## Overview

The **Music Genre Classifier** is an end-to-end machine learning project covering audio preprocessing, feature engineering, model development, evaluation, inference, containerization, and cloud deployment.

Audio tracks are processed using **Librosa** to extract a 28-dimensional feature vector representing timbral, harmonic, spectral, and temporal characteristics of the audio.

Multiple machine learning approaches were explored during model development:

* Logistic Regression
* Support Vector Machine (SVM)
* Random Forest
* Convolutional Neural Network (CNN)

The trained CNN is integrated into a **Streamlit** web application that provides an interactive interface for music genre classification.

The project also includes **Docker** support for containerized execution and is publicly deployed using **Streamlit Community Cloud**.

---

## Key Features

* **Audio Upload** — Upload `.wav` audio files through an interactive web interface.
* **Audio Playback** — Listen to uploaded tracks directly within the application.
* **Audio Feature Extraction** — Extract 28 acoustic features using Librosa.
* **Feature Preprocessing** — Apply a fitted `StandardScaler` consistent with the model training pipeline.
* **CNN-Based Classification** — Perform genre inference using a trained Convolutional Neural Network.
* **Real-Time Prediction** — Process uploaded audio and display the predicted genre.
* **Model Comparison** — Explore traditional machine learning algorithms alongside deep learning.
* **Docker Support** — Run the application in an isolated and reproducible containerized environment.
* **Cloud Deployment** — Access the application publicly through Streamlit Community Cloud.

---

## Supported Genres

The model classifies audio into one of the following 10 genres:

* Blues
* Classical
* Country
* Disco
* Hip-Hop
* Jazz
* Metal
* Pop
* Reggae
* Rock

---

## Application Screenshots


### Home Page

The application provides a simple interface where users can upload a `.wav` audio file for music genre classification.

![Music Genre Classifier Home Page](images/home.png)



### Genre Prediction

The trained CNN processes the extracted audio features and displays the predicted music genre.

![Music Genre Prediction Result](images/prediction-result.png)

---

## Machine Learning Pipeline

The application follows a consistent preprocessing and inference pipeline to transform an uploaded audio file into a genre prediction.

```text
.wav Audio File
       |
       v
Audio Loading with Librosa
       |
       v
Feature Extraction
       |
       |-- 13 MFCCs
       |-- 12 Chroma Features
       |-- 1 Spectral Centroid
       |-- 1 Spectral Rolloff
       `-- 1 Zero-Crossing Rate
       |
       v
28-Dimensional Feature Vector
       |
       v
StandardScaler Transformation
       |
       v
CNN Input Reshaping
       |
       v
CNN Model Inference
       |
       v
Class Probabilities
       |
       v
Highest Probability Class
       |
       v
Predicted Music Genre
```

---

## Feature Extraction

Each uploaded audio file is processed to extract a total of **28 audio features**:

* **13 MFCCs (Mel-Frequency Cepstral Coefficients)** — Capture timbral characteristics of the audio.
* **12 Chroma Features** — Represent harmonic and pitch-class information.
* **Spectral Centroid** — Represents the perceived brightness of the sound.
* **Spectral Rolloff** — Represents the frequency below which most of the spectral energy is concentrated.
* **Zero-Crossing Rate** — Measures how frequently the audio waveform changes sign.

The temporal values of these features are aggregated using their mean values to produce a fixed-size **28-dimensional feature vector**.

---

## Tech Stack

### Machine Learning and Audio Processing

* Python
* TensorFlow / Keras
* Scikit-learn
* Librosa
* NumPy
* Pandas
* Joblib

### Application and Deployment

* Streamlit
* Docker
* Git
* GitHub
* Streamlit Community Cloud

---

## Live Application

The deployed application is available at:

### [Open Music Genre Classifier](https://musicgenreclassifier-nrmheeynenqcwlxstzrxve.streamlit.app/)

### How to Use

1. Open the live application.
2. Upload a `.wav` audio file.
3. Use the built-in audio player to verify the uploaded track.
4. Wait while the application extracts audio features and performs model inference.
5. View the predicted music genre.

---

## Local Installation

### Prerequisites

Ensure the following tools are installed:

* Python
* pip
* Git

### 1. Clone the Repository

```bash
git clone https://github.com/AdiyaTakhell/Music_Genre_Classifier.git
cd Music_Genre_Classifier
```

### 2. Create a Virtual Environment

#### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

#### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

---

## Docker Setup

The application can also be executed using Docker, providing an isolated and reproducible runtime environment.

### Prerequisites

Ensure Docker is installed and running.

### 1. Build the Docker Image

Run the following command from the project root directory:

```bash
docker build -t music-genre-classifier .
```

### 2. Run the Docker Container

```bash
docker run --name music-genre-classifier-app -p 8501:8501 music-genre-classifier
```

### 3. Access the Application

Open the following address in your browser:

```text
http://localhost:8501
```

To stop the container:

```bash
docker stop music-genre-classifier-app
```

To remove the container:

```bash
docker rm music-genre-classifier-app
```

---

## Project Structure

```text
Music_Genre_Classifier/
|
|-- images/
|   |-- home.png
|   `-- prediction-result.png
|
|-- app.py
|   `-- Streamlit application and inference pipeline
|
|-- music_genre_cnn.h5
|   `-- Trained CNN model
|
|-- scaler.joblib
|   `-- Fitted StandardScaler used during inference
|
|-- requirements.txt
|   `-- Python runtime dependencies
|
|-- Dockerfile
|   `-- Docker image configuration
|
|-- .gitignore
|   `-- Git ignore rules
|
`-- README.md
    `-- Project documentation
```

---

## Model Inference

When a user uploads an audio file, the application performs the following operations:

1. Loads the trained CNN model and fitted scaler.
2. Loads and preprocesses the uploaded `.wav` audio file.
3. Extracts the 28 audio features.
4. Reshapes the feature vector for preprocessing.
5. Applies the fitted `StandardScaler`.
6. Reshapes the scaled features to match the CNN input dimensions.
7. Passes the processed features to the trained CNN.
8. Obtains the predicted class probabilities.
9. Selects the class with the highest probability.
10. Maps the predicted class index to the corresponding genre.
11. Displays the predicted genre in the Streamlit interface.

The trained model and scaler are cached by the application to reduce repeated loading overhead during inference.

---

## Dataset

This project is based on the **GTZAN Genre Collection**, a widely used dataset for experiments in automatic music genre recognition.

The dataset contains audio tracks distributed across 10 music genres:

* Blues
* Classical
* Country
* Disco
* Hip-Hop
* Jazz
* Metal
* Pop
* Reggae
* Rock

### Reference

> G. Tzanetakis and P. Cook, *Musical Genre Classification of Audio Signals*, IEEE Transactions on Speech and Audio Processing.

---

## Deployment

The application is deployed using **Streamlit Community Cloud**.

The deployment workflow follows:

```text
Local Development
       |
       v
Git Commit
       |
       v
GitHub Repository
       |
       v
Streamlit Community Cloud
       |
       v
Dependency Installation
       |
       v
Application Startup
       |
       v
Public Web Application
```

The project also includes a Docker configuration, allowing the application to run on container-compatible deployment platforms.

---

## Limitations

* The application currently accepts only `.wav` audio files.
* Classification is limited to the 10 genres represented in the training dataset.
* Prediction quality depends on the characteristics and quality of the training data.
* Music genre classification is inherently subjective, and individual tracks may contain characteristics from multiple genres.
* Audio that differs significantly from the model's training distribution may produce less reliable predictions.

---

## Future Improvements

* Support additional audio formats such as `.mp3`, `.flac`, and `.m4a`.
* Display prediction confidence scores for each genre.
* Visualize uploaded audio waveforms and spectrograms.
* Use Mel-spectrograms as direct inputs to a 2D CNN.
* Experiment with more advanced deep learning architectures.
* Add automated unit and integration tests.
* Refactor the application into a modular `src/` architecture.
* Implement CI/CD workflows using GitHub Actions.
* Store large model artifacts using Git LFS or cloud object storage.
* Add model versioning and experiment tracking.
* Improve classification performance through additional training data and hyperparameter optimization.

---

## Acknowledgments

This project uses the **GTZAN Genre Collection** for music genre classification research and experimentation.

Credit to **George Tzanetakis and Perry Cook** for their work on automatic musical genre classification and the GTZAN dataset.

---

## License

This project is intended for educational and portfolio purposes.

Please review the licensing terms of the GTZAN dataset separately before using the dataset or derived artifacts for commercial purposes.


### [View Live Application](https://musicgenreclassifier-nrmheeynenqcwlxstzrxve.streamlit.app/)

### [View Source Code](https://github.com/AdiyaTakhell/Music_Genre_Classifier)
