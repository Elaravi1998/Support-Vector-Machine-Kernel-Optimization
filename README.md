# Support Vector Machine – Kernel Optimization

A practical implementation and study of **Support Vector Machines (SVM)** using Python and Scikit-learn. This project explores linear and non-linear classification, the kernel trick, RBF and polynomial kernels, support vectors, decision boundaries, and the effect of **C** and **Gamma** hyperparameters.

---

## 📌 Project Overview

Support Vector Machine (SVM) is a powerful supervised machine learning algorithm used primarily for classification and regression tasks.

This project provides hands-on implementations of SVM concepts using different datasets and demonstrates how kernel functions and hyperparameters affect model performance.

The project focuses on understanding:

* Linear SVM Classification
* Hard Margin Classification
* Soft Margin Classification
* Support Vectors
* Maximum Margin Decision Boundary
* Kernel Trick
* Linear Kernel
* Polynomial Kernel
* RBF (Radial Basis Function) Kernel
* SVM Decision Boundaries
* Confusion Matrix
* Classification Accuracy
* C Hyperparameter
* Gamma Hyperparameter
* Hyperparameter Optimization
* Support Vector Regression (SVR)

---

## 🎯 Objectives

The main objectives of this project are:

1. Understand the fundamental concept of Support Vector Machines.
2. Implement SVM classification using Scikit-learn.
3. Understand how SVM finds the optimal separating hyperplane.
4. Visualize support vectors and decision boundaries.
5. Compare linear and non-linear SVM classifiers.
6. Understand the Kernel Trick.
7. Analyze the effect of different Gamma values.
8. Analyze the effect of different C values.
9. Understand the relationship between model complexity and overfitting.
10. Experiment with Support Vector Regression.

---

## 🧠 Concepts Covered

### 1. Maximum Margin Classification

SVM attempts to find a separating hyperplane that maximizes the margin between different classes.

The observations closest to the decision boundary are called **support vectors**.

The general idea is:

```text
Class 1       Support Vectors       Class 2

  ●   ●             ●                 ▲   ▲
    ●               │               ▲
                    │
              Decision Boundary
                    │
```

The optimal hyperplane is selected by maximizing the distance between the classes.

---

## 2. Hard Margin SVM

Hard-margin SVM attempts to completely separate the classes without allowing classification errors.

This works well when the dataset is perfectly linearly separable.

However, real-world datasets often contain overlapping or noisy observations.

---

## 3. Soft Margin SVM

Soft-margin SVM allows some observations to violate the margin or even be misclassified.

This introduces the **C hyperparameter**, which controls the penalty associated with misclassification.

### Effect of C

| C Value  | Behavior                             |
| -------- | ------------------------------------ |
| Low C    | Allows more classification errors    |
| Medium C | Balanced margin and classification   |
| High C   | Strongly penalizes misclassification |

A very high C can produce a narrow margin and may increase the risk of overfitting.

---

# 🔬 Kernel Trick

One of the most important concepts explored in this project is the **Kernel Trick**.

Some datasets cannot be separated using a straight line in their original feature space.

Instead of explicitly transforming the data into a higher-dimensional space, kernel functions allow SVM to calculate relationships between observations in that higher-dimensional space.

Common SVM kernels include:

* Linear
* Polynomial
* RBF
* Sigmoid
* Precomputed

---

## 🔹 Linear Kernel

The linear kernel is useful when the classes are approximately linearly separable.

Example implementation:

```python
from sklearn.svm import SVC

classifier = SVC(kernel="linear")
classifier.fit(X_train, y_train)
```

The project visualizes the resulting:

* Decision boundary
* Margin
* Support vectors
* Classification regions

---

# 🔹 RBF Kernel

The **Radial Basis Function (RBF)** kernel is useful for datasets where a linear decision boundary is not sufficient.

Example:

```python
rbf_classifier = SVC(kernel="rbf")

rbf_classifier.fit(X_train, y_train)

y_pred = rbf_classifier.predict(X_test)
```

The RBF kernel can create non-linear decision boundaries and is particularly useful for datasets with complex class distributions.

---

# 🔹 Polynomial Kernel

The project also investigates the polynomial kernel.

Example:

```python
classifier = SVC(
    kernel="poly",
    gamma=input_gamma,
    C=input_C
)
```

The polynomial kernel is useful when the relationship between features and classes can be represented using polynomial relationships.

---

# ⚙️ Gamma Hyperparameter

Gamma controls how strongly an individual training example influences the decision boundary.

The project experiments with multiple Gamma values:

```text
Gamma = 0.001
Gamma = 0.01
Gamma = 0.1
Gamma = 1
```

### Low Gamma

A low Gamma value produces a smoother and broader influence of individual observations.

This can lead to an overly simple decision boundary.

### High Gamma

A higher Gamma value makes the influence of each observation more localized.

This can produce more complex decision boundaries.

Very high Gamma values can increase the possibility of overfitting.

---

# ⚙️ C and Gamma Analysis

The project studies combinations such as:

```text
Gamma = 0.1, C = 0.1
Gamma = 0.1, C = 1
Gamma = 0.1, C = 10
```

This demonstrates how **C and Gamma jointly influence the complexity of an SVM classifier**.

### General interpretation

```text
Low C + Low Gamma
        ↓
Simpler decision boundary

High C + High Gamma
        ↓
More complex decision boundary
        ↓
Potential overfitting
```

The objective is to select hyperparameters that provide a good balance between model complexity and generalization.

---

# 📊 Datasets Used

The notebooks contain experiments using multiple datasets/examples, including:

### Iris Dataset

Used for demonstrating:

* Linear SVM
* Decision boundaries
* Support vectors
* Classification accuracy

### Diabetes Dataset

Used for binary classification experiments with SVM.

### Wine Quality Dataset

Used for SVM classification using the wine-quality data.

### Synthetic Classification Dataset

A synthetic dataset generated using:

```python
make_classification()
```

This dataset is used to study the effect of Gamma and C on SVM decision boundaries.

### XOR Dataset

A synthetic XOR dataset is used to demonstrate why a non-linear kernel such as RBF can be useful when a linear boundary cannot separate the classes.

---

# 📈 Model Evaluation

The project uses several evaluation techniques.

## Accuracy

```python
from sklearn.metrics import accuracy_score

accuracy_score(y_test, y_pred)
```

Accuracy measures the proportion of correctly classified observations.

---

## Confusion Matrix

The project also evaluates predictions using a confusion matrix.

```python
from sklearn.metrics import confusion_matrix

confusion_matrix(y_test, y_pred)
```

This provides a more detailed view of classification performance.

---

# 📉 Decision Boundary Visualization

Decision boundaries are plotted to visually understand how the SVM classifier separates different classes.

The visualizations show:

* Training observations
* Class labels
* Classification regions
* Decision boundaries
* Support vectors

This makes it easier to understand the impact of different kernels and hyperparameters.

---

# 📐 Support Vectors

Support vectors are the observations that play a critical role in defining the SVM decision boundary.

They are typically located:

* Near the margin
* On the margin
* Or within the margin in soft-margin SVM

They can be accessed using:

```python
model.support_vectors_
```

---

# 🤖 Support Vector Regression

The project also contains an example of **Support Vector Regression (SVR)**.

Different kernels are explored:

```python
SVR(kernel="rbf")
SVR(kernel="linear")
SVR(kernel="poly")
```

The experiments demonstrate how SVM concepts can be extended from classification to regression.

---

# 🛠️ Technologies Used

* Python
* NumPy
* Pandas
* Matplotlib
* Seaborn
* Scikit-learn
* Jupyter Notebook
* Excel

---

# 📦 Installation

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/Support-Vector-Machine-Kernel-Optimization.git
```

Navigate to the project directory:

```bash
cd Support-Vector-Machine-Kernel-Optimization
```

Install the required libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn openpyxl jupyter
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

---

# 📂 Project Structure

```text
Support-Vector-Machine-Kernel-Optimization/
│
├── SVM (1).ipynb
├── SVM_Kernel_Trick(1).ipynb
├── svm-c-gamma-hyperparameters-notebook.ipynb
│
├── SVM_Data.xlsx
├── SVM_Material.xlsx
│
├── README.md
│
└── requirements.txt
```

---

# 🚀 How to Run

### Step 1 – Install Python

Make sure Python 3.x is installed.

### Step 2 – Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3 – Start Jupyter Notebook

```bash
jupyter notebook
```

### Step 4 – Open the notebooks

Start with:

```text
SVM (1).ipynb
```

Then explore:

```text
SVM_Kernel_Trick(1).ipynb
```

Finally, study:

```text
svm-c-gamma-hyperparameters-notebook.ipynb
```

---

# 🔍 Key Learning Outcomes

After completing this project, you should be able to:

* Explain how SVM works.
* Understand maximum-margin classification.
* Identify support vectors.
* Explain hard-margin and soft-margin SVM.
* Understand the Kernel Trick.
* Differentiate linear and non-linear SVM.
* Explain the RBF kernel.
* Understand the role of C.
* Understand the role of Gamma.
* Visualize SVM decision boundaries.
* Evaluate SVM using accuracy and confusion matrices.
* Recognize potential overfitting caused by complex decision boundaries.
* Apply SVM to classification and regression problems.

---

# 💡 Important Insight

The experiments demonstrate that there is no single C or Gamma value that is always optimal.

Increasing Gamma can make the decision boundary more complex, while increasing C places a stronger penalty on misclassified observations.

Therefore, **hyperparameter tuning is essential for finding a suitable balance between underfitting and overfitting**.

---

# 🏆 Conclusion

This project provides a practical exploration of **Support Vector Machines and kernel-based learning**.

Starting from basic linear classification, the project progresses toward non-linear classification using kernels and investigates how **C and Gamma** influence SVM performance.

The visual decision-boundary experiments make it easier to understand the mathematical concepts behind SVM and demonstrate why kernel methods are powerful for solving non-linearly separable problems.

---

# 👨‍💻 Author

**Elavarasu Ravi**

Machine Learning | Deep Learning | Data Science

---

## ⭐ If You Found This Project Useful

If this repository helped you understand Support Vector Machines, consider giving it a ⭐ on GitHub.
