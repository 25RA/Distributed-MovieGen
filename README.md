
# Distributed Movie Genre Classification Using Hadoop and PySpark MLlib

A distributed machine learning pipeline for classifying movies into five dominant genres using Hadoop, HDFS, YARN, and PySpark MLlib. The system combines movie titles, genre metadata, and user-generated tags through TF-IDF feature engineering and evaluates progressively refined Logistic Regression models using a three-node Hadoop cluster.

## Overview

Movie streaming platforms manage large and continuously growing catalogs, making automated genre classification an important component of content organization, search, and recommendation systems.

This project presents a distributed movie genre classification system built on the **MovieLens 32M dataset**. It integrates Hadoop-based storage and resource management with PySpark MLlib to process movie metadata and train machine learning models across a distributed cluster.

The proposed approach combines three metadata sources:

- **Movie titles:** Textual information extracted from movie names.
- **Genre metadata:** Existing genre descriptions associated with each movie.
- **User tags:** User-generated descriptions that capture themes, tone, and contextual information.

These features are combined into a unified TF-IDF representation and used to train a One-vs-Rest Logistic Regression classifier.

The proposed model achieves **91.28% accuracy and a weighted F1-score of 0.9124** on a held-out test set of 8,461 movies.

## System Architecture

The overall workflow covers distributed data storage, preprocessing, feature engineering, model training, and evaluation.

![System Architecture](architecture.png)

*Figure 1. Overall architecture of the distributed movie genre classification pipeline.*

## Dataset

The project uses the [MovieLens 32M dataset](https://grouplens.org/datasets/movielens/32m/), which contains movie metadata, user ratings, and user-generated tags.

| Dataset file | Records | Description |
|---|---:|---|
| `movies.csv` | 87,585 | Movie titles and genre metadata |
| `tags.csv` | 2,000,072 | User-generated movie tags |
| `ratings.csv` | 32,000,204 | User ratings |

The three datasets are joined using `movieId` through PySpark.

### Genre Selection and Class Balancing

Five dominant genres are selected:

- Drama
- Comedy
- Action
- Adventure
- Thriller

Each movie is assigned its first matching genre as its dominant class. Genre-stratified undersampling is then applied to reduce class imbalance.

| Genre | Original samples | Selected samples |
|---|---:|---:|
| Drama | 20,680 | 15,000 |
| Comedy | 18,463 | 13,500 |
| Action | 9,668 | 9,668 |
| Adventure | 3,302 | 3,302 |
| Thriller | 1,434 | 1,434 |
| **Total** | **53,547** | **42,904** |

The resulting dataset contains 42,904 movie records and is divided into:

- Training: 34,443 records (80%)
- Testing: 8,461 records (20%)
- Random seed: 42

## Methodology

### 1. Data Preprocessing

The raw MovieLens datasets are processed using PySpark.

The preprocessing workflow includes:

- Joining movie, tag, and rating data using `movieId`.
- Removing records with missing identifiers, genres, or tags.
- Extracting dominant genres from the available genre labels.
- Aggregating user tags for each movie.
- Cleaning and preparing textual metadata using `StopWordsRemover`.

### 2. Feature Engineering

Three metadata streams are combined into a unified textual representation.

| Feature stream | Description |
|---|---|
| Title-based features | Lowercased movie titles with year information removed |
| Genre-based features | Pipe-delimited genre metadata converted into tokens |
| User-tag features | Aggregated user tags representing movie themes and characteristics |

A six-stage Spark ML pipeline transforms the textual data into numerical features:

1. `StringIndexer`
2. `Tokenizer`
3. `StopWordsRemover`
4. `HashingTF`
5. `IDF`
6. `VectorAssembler`

The final representation consists of **10,000-dimensional sparse TF-IDF feature vectors**.

### 3. Progressive Model Evaluation

Three model configurations are evaluated using the same dataset split and feature pipeline.

| Model | Configuration | Accuracy |
|---|---|---:|
| Logistic Regression | Baseline model | 58.44% |
| One-vs-Rest | Moderately tuned Logistic Regression | 60.03% |
| Optimized LR + OvR | Proposed model | **91.28%** |

The proposed model uses optimized Logistic Regression parameters inside an One-vs-Rest framework.

**Proposed model hyperparameters:**

| Parameter | Value |
|---|---:|
| `maxIter` | 500 |
| `regParam` | 0.0005 |
| `elasticNetParam` | 0.1 |
| `standardization` | True |
| `tol` | 1e-7 |

The One-vs-Rest strategy trains separate binary classifiers for the five genre classes.

## Hadoop and PySpark Implementation

The distributed processing environment consists of a three-node Hadoop cluster with one master node and two worker nodes.

### Cluster Configuration

| Component | Configuration |
|---|---|
| Operating System | Ubuntu 24.04 |
| Java | OpenJDK 8 |
| Hadoop | 3.3.6 |
| Apache Spark | 3.5.0 |
| PySpark | 3.5.0 |
| Python | 3.8.10 |
| Resource Manager | YARN |
| HDFS Replication Factor | 2 |

### Distributed Execution

- HDFS stores the processed dataset across the cluster.
- YARN manages cluster resources and application execution.
- Spark executes distributed preprocessing and machine learning operations.
- MLlib provides the Logistic Regression and One-vs-Rest implementations.

Spark was configured in YARN cluster mode with two executors, two cores per executor, and 4 GB memory for the driver and each executor.

The proposed model completed training in **431.84 seconds (approximately 7.2 minutes)**.

## Results and Evaluation

The proposed LR+OvR model was evaluated on 8,461 held-out test samples.

### Overall Performance

| Model | Accuracy | Weighted F1 | Weighted Precision | Weighted Recall |
|---|---:|---:|---:|---:|
| LR Baseline | 58.44% | 0.5331 | 0.6398 | 0.5844 |
| OvR Intermediate | 60.03% | 0.5561 | 0.6492 | 0.6003 |
| **LR+OvR Proposed** | **91.28%** | **0.9124** | **0.9134** | **0.9128** |

The optimized LR+OvR model improves accuracy by 32.84 percentage points over standalone Logistic Regression and 31.25 percentage points over the intermediate OvR configuration.

### Per-Genre Performance

| Genre | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Drama | 0.8859 | 0.9431 | 0.9136 |
| Comedy | 0.9140 | 0.8944 | 0.9041 |
| Action | 0.9648 | 0.9465 | 0.9556 |
| Adventure | 0.8921 | 0.7666 | 0.8246 |
| Thriller | 0.8876 | 0.8464 | 0.8665 |
| **Weighted Average** | **0.9134** | **0.9128** | **0.9124** |

Action achieves the highest F1-score, while Adventure has comparatively lower recall due to overlap with Comedy-related themes and tags.

### Observed Classification Challenges

The confusion matrix reveals several recurring classification patterns:

- Adventure movies are sometimes classified as Comedy due to overlapping family and animation-related tags.
- Drama and Comedy show confusion because of shared textual representations.
- Thriller movies are occasionally classified as Drama due to similar descriptive vocabulary.

## Limitations

The current implementation has several limitations:

- **Single-label classification:** Each movie is assigned one dominant genre, although movies can belong to multiple genres.
- **Undersampling:** Reducing the Drama and Comedy classes discards some available training information.
- **Feature representation:** TF-IDF captures word importance but does not fully model word order or deeper semantic relationships.
- **Genre coverage:** The current implementation focuses on five genres rather than all eighteen MovieLens genres.
- **Cluster scale:** Experiments were conducted on a three-node cluster; performance on larger clusters has not yet been established.
- **Label dependencies:** The independent binary classifiers in OvR do not explicitly model relationships between co-occurring genres.

## Future Work

Potential directions for further development include:

- Exploring distributed Word2Vec and FastText embeddings.
- Evaluating lightweight transformer-based text representations.
- Extending the classification task to all eighteen MovieLens genres.
- Investigating true multi-label genre classification.
- Exploring class-weighted learning and SMOTE.
- Evaluating automatic Spark configuration tuning.
- Benchmarking performance on larger Hadoop clusters.
- Integrating Kafka with Spark Structured Streaming for real-time genre classification.

## Technologies Used

- **Distributed Computing:** Apache Hadoop, HDFS, YARN
- **Data Processing:** Apache Spark, PySpark
- **Machine Learning:** Spark MLlib, Logistic Regression, One-vs-Rest
- **Feature Engineering:** TF-IDF, HashingTF, IDF
- **Dataset:** MovieLens 32M
- **Programming Language:** Python

## Getting Started

### Prerequisites

The experimental environment used in this project consists of:

- Ubuntu 24.04
- OpenJDK 8
- Hadoop 3.3.6
- Apache Spark 3.5.0
- PySpark 3.5.0
- Python 3.8.10

A configured Hadoop cluster with HDFS and YARN is required to reproduce the distributed execution environment.

### Installation

Clone the repository:

```bash
git clone https://github.com/25RA/Distributed-MovieGen.git
cd Distributed-MovieGen
```

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

### Execution

1. Configure Hadoop, HDFS, and YARN for the cluster environment.
2. Start the required Hadoop and Spark services.
3. Place the MovieLens dataset in the configured HDFS location.
4. Open `Big_Data_Notebook.ipynb` and configure the dataset and cluster paths.
5. Execute the preprocessing, feature engineering, model training, and evaluation workflow.

*Note: The notebook and cluster environment must be configured with the corresponding paths and services before execution.*
