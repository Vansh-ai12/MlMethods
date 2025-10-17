import pandas as pd

from sklearn.datasets import load_iris

iris = load_iris()

df = pd.DataFrame(iris.data, columns=iris.feature_names)

# print(df.head())

df['target'] = iris.target

df["flower_name"] = df.target.apply(lambda x : iris.target_names[x])

df0=df[:50]
df1=df[50:100]
df2=df[100:150]
#Dataset is like divivded in such a way that first 50 is one type of flowe and second 50 another type and 3rd fifty third type
import matplotlib.pyplot as plt

# plt.xlabel("sepal length")
# plt.ylabel("sepal width")

# plt.scatter(df0["sepal length (cm)"],df0["sepal width (cm)"], color="green", marker="+")
# plt.scatter(df1["sepal length (cm)"],df1["sepal width (cm)"], color="blue", marker=".")

# plt.show()

from sklearn.model_selection import train_test_split

X =  df.drop(['target','flower_name'] , axis='columns')

Y= df.target

X_train, X_test , y_train , y_test =  train_test_split(X,Y,test_size=0.2,random_state=1)

# print(len(X_train))

#Create a K nearest Neighbour clasifier

from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier(n_neighbors=10)

knn.fit(X_train,y_train)

# print(knn.score(X_test,y_test))

from sklearn.metrics import confusion_matrix

y_pred = knn.predict(X_test)

cm=confusion_matrix(y_test,y_pred)

import seaborn as sn

plt.figure(figsize=(7,5))
sn.heatmap(cm,annot=True)
plt.xlabel("Predicted")
plt.ylabel("Truth")
plt.show()

from sklearn.metrics import classification_report


print(classification_report(y_test,y_pred))
