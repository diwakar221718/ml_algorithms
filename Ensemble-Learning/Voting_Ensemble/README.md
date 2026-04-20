# 🗳️ Voting Ensemble

Voting Ensemble combines multiple models to improve prediction accuracy by aggregating their outputs.

---

## 🔧 Types
- **Hard Voting** → Majority class vote  
- **Soft Voting** → Average predicted probabilities  

---

## 📂 Files
- `01_Theory.ipynb` → Concepts  
- `02_Implementation.ipynb` → Code (VotingClassifier)  
- `03_Practice.ipynb` → Experiments  

---

## 🔗 Kaggle Notebook
👉 [View on Kaggle](https://www.kaggle.com/code/dy221718/1-voting-ensemble/edit)

---

## 🛠️ Tech
Python, scikit-learn, NumPy, Pandas

---

## 💡 Example
```python
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

voting = VotingClassifier(
    estimators=[
        ('lr', LogisticRegression()),
        ('knn', KNeighborsClassifier()),
        ('svc', SVC(probability=True))
    ],
    voting='soft'
)
