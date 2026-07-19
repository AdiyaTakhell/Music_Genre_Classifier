import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


CSV_PATH = "features.csv"


try:
    features_df = pd.read_csv(CSV_PATH)

    print("DataFrame loaded successfully!")

    print("\n--- DataFrame Info ---")
    features_df.info()

    print("\n--- DataFrame Statistical Summary ---")
    print(features_df.describe())

    print("\n--- Missing Values Check ---")
    if features_df.isnull().sum().sum() == 0:
        print("Conclusion: The dataset has no missing values.")
    else:
        print("Conclusion: The dataset contains missing values.")

    # Genre names must match the integer encoding in the dataset.
    genre_names = [
        "blues",
        "classical",
        "country",
        "disco",
        "hiphop",
        "jazz",
        "metal",
        "pop",
        "reggae",
        "rock",
    ]

    # Visualize the class distribution to assess dataset balance.
    sns.set_style("whitegrid")
    plt.figure(figsize=(12, 6))

    ax = sns.countplot(
        x="genre_label",
        data=features_df,
        palette="viridis",
    )

    ax.set_title(
        "Distribution of Music Genres in the Dataset",
        fontsize=16,
    )
    ax.set_xlabel("Genre", fontsize=12)
    ax.set_ylabel("Number of Segments", fontsize=12)
    ax.set_xticklabels(genre_names, rotation=30)

    plt.tight_layout()
    plt.show()

    print("\n--- Generating Violin Plot for First MFCC ---")

    # Compare the distribution of the first MFCC feature across genres.
    plt.figure(figsize=(14, 7))

    violin_ax = sns.violinplot(
        x="genre_label",
        y="0",
        data=features_df,
        palette="Spectral",
    )

    violin_ax.set_title(
        "First MFCC (Timbre/Energy) Distribution Across Genres",
        fontsize=18,
    )
    violin_ax.set_xlabel("Genre", fontsize=14)
    violin_ax.set_ylabel("MFCC 1 Value", fontsize=14)
    violin_ax.set_xticklabels(
        genre_names,
        rotation=30,
        ha="right",
    )

    plt.tight_layout()
    plt.show()

    print("\n--- Computing Correlation Matrix ---")

    # Measure pairwise linear relationships between numerical features.
    correlation_matrix = features_df.corr()

    print("Correlation matrix computed successfully.")

    plt.figure(figsize=(18, 15))

    sns.heatmap(
        correlation_matrix,
        cmap="coolwarm",
        annot=False,
    )

    plt.title(
        "Correlation Matrix of Music Features",
        fontsize=20,
    )

    plt.tight_layout()
    plt.show()

except FileNotFoundError:
    print(f"Error: The file at '{CSV_PATH}' was not found.")
    print(
        "Please ensure you have run the 'feature_extractor.py' "
        "script first to generate the dataset."
    )

except Exception as e:
    print(f"An error occurred while loading the DataFrame: {e}")