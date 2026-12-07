<div align="center">

# An Automatic Machine Learning based Customer Segmentation Model with RFM Analysis

**Thai Hoc Nguyen** and **Xuan Thi Tran**

[![ICTA 2024](https://img.shields.io/badge/Paper_%C2%B7_ICTA_2024-4285F4?style=flat&logo=googlescholar&logoColor=white)](https://books.google.com.vn/books?hl=vi&lr=&id=U7VNEQAAQBAJ&oi=fnd&pg=PA151&ots=nVD6xihs4e&sig=0ttGfynVgVQVw_Xn1QdzW0_babM&redir_esc=y#v=onepage&q&f=false)

[![Python](https://img.shields.io/badge/Python_3.9+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Hadoop](https://img.shields.io/badge/Apache_Hadoop-FFCC00?style=flat&logo=apachehadoop&logoColor=black)](https://hadoop.apache.org/)
[![Spark](https://img.shields.io/badge/Apache_Spark-E25A1C?style=flat&logo=apachespark&logoColor=white)](https://spark.apache.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![DVC](https://img.shields.io/badge/DVC-945DD6?style=flat&logo=dvc&logoColor=white)](https://dvc.org/)

</div>

## 📌 Introduction

The focus of many companies is to provide the best products and services to attract attention in the market. Each customer has different preferences due to variations in age, gender, and other personal factors. Purchasing behavior is a significant indicator that helps determine customer preferences. To achieve this, businesses must classify customers with similar behaviors into segments. Customer segmentation based on direct or indirect interaction behavior can be challenging due to the difficulty in selecting key features that highlight those interactions.

The RFM model-referring to **Recency**, **Frequency**, and **Monetary** value-is an effective technique to expose valuable insights into customer behavior. Combining the K-Means clustering algorithm with RFM analysis offers a promising solution for customer segmentation.

With the continuous growth of transaction data, deploying a machine learning segmentation pipeline on a Big Data system is essential. Hadoop and Apache Spark are among the most widely adopted Big Data storage and processing frameworks. In this study, we propose an automatic machine learning-based customer segmentation solution built on Apache Spark with customer transaction data stored in HDFS.

## ⚙️ Environment Setup

### Clone the Repository

```bash
git clone https://github.com/nthaihoc/rfm-segmentation-ml.git
cd rfm-segmentation-ml
```

### Virtual Environment & Dependencies

This project uses `pyproject.toml` (PEP 621) and supports Python `>= 3.9`.

**Recommended (using [`uv`](https://docs.astral.sh/uv/)):**

```bash
uv venv .venv --python 3.12
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv pip install -e ".[dev]"
```

**Alternative (using standard `pip`):**

```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -e ".[dev,dvc]"
```

### Hadoop and Spark (Optional - Cluster Mode)

To reproduce experiments in distributed HDFS/YARN mode (`spark.mode: "hdfs"` in `params.yaml`), install Hadoop and Spark first:

- [Installing latest Hadoop 3.4 on Ubuntu](https://medium.com/@nsidana123/installing-latest-hadoop-3-4-on-ubuntu-2024-easy-installation-guide-874f889fede7)
- [How to Install Spark on Ubuntu](https://medium.com/@redswitches/how-to-install-spark-on-ubuntu-965266d290d6)

> **Note:** Running PySpark stages (`transform`, `train`, `evaluate`) requires a Java Runtime (JDK 8/11/17) installed on your system.

## 📁 Repository Structure

```text
rfm-segmentation-ml/
├── pyproject.toml              # Package metadata, dependencies, ruff & pytest config
├── params.yaml                 # Centralized pipeline parameters (paths, Spark mode, k range)
├── dvc.yaml                    # Reproducible DVC pipeline definition
├── main.py                     # Backward-compatible entrypoint (python / spark-submit)
├── data/
│   ├── raw/                    # Place raw transaction CSV here (final-customer.csv)
│   └── processed/              # Transformed RFM CSV and scaled Parquet features
├── artifacts/
│   ├── models/                 # Trained K-Means models (kmeans_k_2 .. kmeans_k_9, gitignored)
│   └── results/                # Silhouette scores JSON, curve plot, and cluster profiles CSV
├── src/
│   ├── config.py               # YAML configuration loader & validator
│   ├── data/                   # RFM calculation, Box-Cox & cube-root transformation
│   ├── spark/                  # SparkSession factory, VectorAssembler, StandardScaler
│   ├── models/                 # K-Means trainer & Silhouette evaluator
│   ├── pipeline/               # End-to-end & staged CLI runner
│   └── utils/                  # Logging and I/O helpers
└── tests/                      # Unit tests
```

## 🚀 Running the Pipeline

### Prepare Dataset

Place your raw e-commerce transaction CSV at `data/raw/final-customer.csv` (or update `data.raw_path` in `params.yaml`). Required columns:
`CustomerID`, `InvoiceDate`, `InvoiceNo`, `Quantity`, `UnitPrice`.

### Local Mode (Default)

```bash
# Run full pipeline via installed CLI entrypoint
rfm-pipeline --config params.yaml --stage all

# Or run via main.py
python3 main.py --config params.yaml
```

You can also execute an individual stage (`ingest`, `transform`, `train`, `evaluate`):

```bash
rfm-pipeline --stage evaluate
```

### Cluster Mode (Hadoop HDFS + Spark YARN)

1. Upload the processed RFM CSV to HDFS:
   ```bash
   hdfs dfs -mkdir -p /nthaihoc/data
   hdfs dfs -put -f data/processed/rfm-customer.csv /nthaihoc/data/
   ```
2. Set `spark.mode: "hdfs"` and `spark.master: "yarn"` in `params.yaml`.
3. Submit the Spark job:
   ```bash
   spark-submit --master yarn --deploy-mode client main.py --config params.yaml
   ```

### DVC Pipeline & Quality Checks

```bash
dvc repro       # Reproduce DVC stages
ruff check .    # Lint & PEP8 check
pytest -v       # Run unit tests
```

## 📊 Experimental Results

K-Means clustering is evaluated over $k \in [2, 9]$ using the Silhouette score (`artifacts/results/silhouette_scores.json`):

| Clusters ($k$) | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Silhouette Score** | **0.5727** | 0.4652 | 0.4317 | 0.4320 | 0.4179 | 0.4269 | 0.4091 | 0.4144 |

<div align="center">
  <img src="artifacts/results/silhouette_scores.png" alt="Silhouette Scores for K-Means" width="75%" />
</div>

## 🤝 Contributing

For feedback or questions, please contact [**thaihoc.ictu@gmail.com**](mailto:thaihoc.ictu@gmail.com).

## 📖 Citation

```bibtex
@inproceedings{xuan2024automatic,
  title={An Automatic Machine Learning Based Customer Segmentation Model with RFM Analysis},
  author={Xuan, Tran Thi and Hoc, Nguyen Thai},
  booktitle={Advances in Information and Communication Technology: Proceedings of the 3rd International Conference ICTA 2024},
  pages={151},
  organization={Springer Nature}
}
```
