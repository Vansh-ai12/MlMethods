from sklearn.datasets import load_wine

import pandas as pd

wine = load_wine()

df = pd.DataFrame(wine.data,columns=wine.feature_names)

df['target'] = wine.target


from sklearn.model_selection import train_test_split

X_train , X_test , y_train , y_test = train_test_split(wine.data,wine.target, test_size=0.3,random_state=100)

from sklearn.naive_bayes import GaussianNB , MultinomialNB

model1 = GaussianNB()

model1.fit(X_train , y_train)


model2 = MultinomialNB()

model2.fit(X_train,y_train)

print("Model1 Score=",model1.score(X_test,y_test))

print("Model2 Score=",model2.score(X_test,y_test))

#Here we didnt use CountVector cuz everything is numerical