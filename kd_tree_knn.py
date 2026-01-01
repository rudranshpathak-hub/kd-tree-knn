#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import time
from collections import Counter
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score


# In[14]:


iris = load_iris()
X = iris.data      
y = iris.target    

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)
print("Training and Testing Samples:")
print("Training samples:", X_train.shape[0])
print("Test samples:", X_test.shape[0])


# In[3]:


class KDNode:
    def __init__(self, point, label, axis, left=None, right=None):
        self.point = point      # Feature vector
        self.label = label      # Class label
        self.axis = axis        # Split axis
        self.left = left
        self.right = right


# In[4]:


def build_kdtree(points, labels, depth=0):
    if len(points) == 0:
        return None

    k = points.shape[1]            
    axis = depth % k               

    # Sort points along selected axis
    sorted_idx = points[:, axis].argsort()
    points = points[sorted_idx]
    labels = labels[sorted_idx]
    
    median = len(points) // 2
    return KDNode(
        point=points[median],
        label=labels[median],
        axis=axis,
        left=build_kdtree(points[:median], labels[:median], depth + 1),
        right=build_kdtree(points[median + 1:], labels[median + 1:], depth + 1)
    )


# In[5]:


kd_tree = build_kdtree(X_train, y_train)
print("KD-Tree built successfully")


# In[6]:


def euclidean_distance(point1, point2):
    return np.linalg.norm(point1 - point2)


# In[7]:


def knn_search(node, target, k, neighbors):
    if node is None:
        return
    
    dist = euclidean_distance(target, node.point)
    neighbors.append((dist, node.label))
    neighbors.sort(key=lambda x: x[0])
    
    if len(neighbors) > k:
        neighbors.pop()
        
    axis = node.axis
    diff = target[axis] - node.point[axis]
    close_branch = node.left if diff < 0 else node.right
    away_branch = node.right if diff < 0 else node.left
    knn_search(close_branch, target, k, neighbors)
    
    if len(neighbors) < k or abs(diff) < neighbors[-1][0]:
        knn_search(away_branch, target, k, neighbors)


# In[8]:


def predict_kdtree(root, X, k=3):
    predictions = []
    for point in X:
        neighbors = []
        knn_search(root, point, k, neighbors)
        labels = [label for _, label in neighbors]
        majority_label = Counter(labels).most_common(1)[0][0]
        predictions.append(majority_label)
    return np.array(predictions)


# In[9]:


k = 3
y_pred_kd = predict_kdtree(kd_tree, X_test, k)
accuracy_kd = accuracy_score(y_test, y_pred_kd)
print("KD-Tree kNN Accuracy:", accuracy_kd)


# In[10]:


brute_knn = KNeighborsClassifier(
    n_neighbors=3,
    algorithm="brute",
    metric="euclidean"
)
brute_knn.fit(X_train, y_train)
y_pred_brute = brute_knn.predict(X_test)
accuracy_brute = accuracy_score(y_test, y_pred_brute)
print("Brute-force kNN Accuracy:", accuracy_brute)


# In[11]:


start_time = time.perf_counter()
_ = predict_kdtree(kd_tree, X_test, k=3)
kd_time = time.perf_counter() - start_time
avg_kd_time = kd_time / len(X_test)
print(f"KD-tree total prediction time: {kd_time:.6f} seconds")
print(f"KD-tree avg time per query: {avg_kd_time * 1000:.6f} ms")


# In[12]:


start_time = time.perf_counter()
_ = brute_knn.predict(X_test)
brute_time = time.perf_counter() - start_time
avg_brute_time = brute_time / len(X_test)
print(f"Brute-force total prediction time: {brute_time:.6f} seconds")
print(f"Brute-force avg time per query: {avg_brute_time * 1000:.6f} ms")


# In[13]:


print("\n=== Performance Comparison ===")
print(f"KD-tree Accuracy       : {accuracy_kd:.4f}")
print(f"Brute-force Accuracy   : {accuracy_brute:.4f}")
print(f"KD-tree Avg Query Time : {avg_kd_time * 1000:.6f} ms")
print(f"Brute Avg Query Time   : {avg_brute_time * 1000:.6f} ms")


# In[ ]:




