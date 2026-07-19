import streamlit as st
import tensorflow as tf
import numpy as np
import librosa
import joblib


@st.cache_resource
def load_model_and_scaler():
    """
    Load and cache resources required for music genre prediction.

    Returns:
        tuple:
            model: Pre-trained TensorFlow/Keras CNN model.
            scaler: Fitted scaler used to normalize audio features.
            genre_mapping (dict): Mapping of model class indices to genre names.

    Note:
        The scaler and class mapping must match those used during model training.
    """
    try:
        model = tf.keras.models.load_model(
            "music_genre_cnn.h5",
            compile=False
        )

        scaler = joblib.load("scaler.joblib")

        # Class order must match the target encoding used during training.
        genre_mapping = {
            0: "blues",
            1: "classical",
            2: "country",
            3: "disco",
            4: "hiphop",
            5: "jazz",
            6: "metal",
            7: "pop",
            8: "reggae",
            9: "rock"
        }

        return model, scaler, genre_mapping

    except FileNotFoundError as e:
        st.error(
            f"Error loading model or scaler file: {e}. "
            "Please ensure the required files are in the correct directory."
        )
        st.stop()

    except Exception as e:
        st.error(
            f"An unexpected error occurred while loading "
            f"the model or scaler: {e}"
        )
        st.stop()


def extract_features(
    audio_file,
    sample_rate=22050,
    n_mfcc=13,
    n_chroma=12
):
    """
    Extract a fixed-length acoustic feature vector from an audio file.

    The extracted features consist of 13 MFCCs, 12 chroma features,
    spectral centroid, spectral rolloff, and zero-crossing rate.

    Args:
        audio_file: File-like audio object from Streamlit's file uploader.
        sample_rate (int): Target audio sampling rate. Defaults to 22050 Hz.
        n_mfcc (int): Number of MFCC coefficients. Defaults to 13.
        n_chroma (int): Number of chroma features. Defaults to 12.

    Returns:
        np.ndarray | None:
            One-dimensional feature vector on success, or None if
            feature extraction fails.

    Note:
        Feature parameters and ordering must match the preprocessing
        pipeline used during model training.
    """
    try:
        # Reset the file stream before Librosa reads the uploaded audio.
        audio_file.seek(0)

        y, sr = librosa.load(
            audio_file,
            sr=sample_rate,
            duration=30
        )

        if y.size == 0:
            st.error("The uploaded file contains no audio data.")
            return None

        mfccs = librosa.feature.mfcc(
            y=y,
            sr=sr,
            n_mfcc=n_mfcc
        )
        mfccs_mean = np.mean(mfccs, axis=1)

        chroma = librosa.feature.chroma_stft(
            y=y,
            sr=sr,
            n_chroma=n_chroma
        )
        chroma_mean = np.mean(chroma, axis=1)

        spectral_centroid = librosa.feature.spectral_centroid(
            y=y,
            sr=sr
        )
        spectral_centroid_mean = np.mean(spectral_centroid)

        spectral_rolloff = librosa.feature.spectral_rolloff(
            y=y,
            sr=sr
        )
        spectral_rolloff_mean = np.mean(spectral_rolloff)

        zcr = librosa.feature.zero_crossing_rate(y)
        zcr_mean = np.mean(zcr)

        # Feature order must remain consistent with the training pipeline.
        features = np.concatenate([
            mfccs_mean,
            chroma_mean,
            np.array([spectral_centroid_mean]),
            np.array([spectral_rolloff_mean]),
            np.array([zcr_mean])
        ])

        expected_features = n_mfcc + n_chroma + 3

        if features.shape[0] != expected_features:
            st.error(
                f"Expected {expected_features} features, "
                f"but extracted {features.shape[0]}."
            )
            return None

        return features

    except Exception as e:
        st.error(f"Error processing audio file: {e}")
        return None


def predict_genre(audio_file):
    """
    Predict the music genre of an uploaded audio file.

    The inference pipeline extracts acoustic features, applies the fitted
    scaler, reshapes the data for Conv1D input, performs model inference,
    and maps the predicted class index to a genre.

    Args:
        audio_file: File-like audio object from Streamlit's file uploader.

    Returns:
        str: Predicted genre or an error message if prediction fails.
    """
    model, scaler, genre_mapping = load_model_and_scaler()

    features = extract_features(audio_file)

    if features is None:
        return (
            "Error: Could not process the audio file. "
            "Please try a different file."
        )

    try:
        # StandardScaler requires input with shape (samples, features).
        features_reshaped = features.reshape(1, -1)
        features_scaled = scaler.transform(features_reshaped)

    except Exception as e:
        st.error(f"Error during feature scaling: {e}")
        return "Error: Feature scaling failed."

    # Conv1D requires input with shape (batch, features, channels).
    features_cnn = np.expand_dims(
        features_scaled,
        axis=-1
    )

    try:
        prediction_probs = model.predict(
            features_cnn,
            verbose=0
        )

    except Exception as e:
        st.error(f"Error during model prediction: {e}")
        return "Error: Model prediction failed."

    predicted_index = int(
        np.argmax(prediction_probs[0])
    )

    predicted_genre = genre_mapping.get(
        predicted_index,
        "Unknown Genre"
    )

    return predicted_genre


def main():
    """
    Build and run the Streamlit user interface.

    Allows users to upload and preview a WAV audio file, run the
    classification pipeline, and view the predicted music genre.
    """
    st.title("🎵 Music Genre Classification App")

    st.write(
        "Welcome! This application uses a Convolutional Neural Network (CNN) "
        "to predict the genre of a music track."
    )

    st.write(
        "**Instructions:** Please upload a short audio file in `.wav` format "
        "to get started."
    )

    uploaded_file = st.file_uploader(
        "Drag and drop your audio file here",
        type=["wav"]
    )

    if uploaded_file is not None:
        st.audio(
            uploaded_file,
            format="audio/wav"
        )

        with st.spinner("Classifying your track... 🎶"):
            predicted_genre = predict_genre(uploaded_file)

        st.subheader("Prediction Result")

        st.markdown(
            f"## **{predicted_genre.capitalize()}**"
        )


if __name__ == "__main__":
    main()