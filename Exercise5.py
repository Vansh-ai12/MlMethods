from sklearn.model_selection import cross_val_score
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

iris = load_iris()

print(cross_val_score(LogisticRegression(),iris.data,iris.target,cv=3))

print(cross_val_score(RandomForestClassifier(),iris.data,iris.target,cv=3))

print(cross_val_score(SVC(),iris.data,iris.target,cv=3))