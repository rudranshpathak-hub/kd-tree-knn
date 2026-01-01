# KD-Tree Based k-Nearest Neighbors

## Overview
This project implements a balanced k-d tree from scratch to accelerate k-nearest neighbor (kNN) classification and evaluates its performance against brute-force kNN search.

The goal of the project is to demonstrate how spatial data structures such as KD-trees can significantly reduce nearest neighbor query time while maintaining the same classification accuracy.

---

## Key Features
- Balanced KD-tree construction using median splits across dimensions
- Recursive k-nearest neighbor search with backtracking
- kNN classification using majority voting
- Performance benchmarking against brute-force kNN

---

## Dataset
- Iris dataset (`sklearn.datasets.load_iris`)
- 4-dimensional feature space
- 3-class classification problem

---

## Technologies Used
- Python 3
- NumPy
- scikit-learn (dataset loading and baseline comparison)

---

## Experimental Setup
- Train-test split: 70% training, 30% testing
- Number of neighbors (k): 3
- Distance metric: Euclidean distance
- Evaluation metrics: classification accuracy and average query time

---

## Results & Analysis
Both KD-tree based kNN and brute-force kNN achieved identical classification accuracy on the Iris dataset. This is expected due to the dataset’s low dimensionality and well-separated class boundaries.

However, KD-tree based kNN demonstrated significantly improved query efficiency. On average, KD-tree queries were approximately **3× faster** than brute-force kNN searches while maintaining the same predictive performance.

These results highlight that KD-trees primarily improve search efficiency rather than classification accuracy for low-dimensional datasets, and their benefits become more pronounced as dataset size grows.

---

## How to Run
- Open and run the Jupyter notebook: `kd_tree_knn.ipynb`
- Alternatively, execute the exported Python script if available

---

## Conclusion
This project confirms that KD-tree based nearest neighbor search provides a practical and efficient alternative to brute-force kNN, offering substantial performance improvements without sacrificing accuracy.
