import pandas as pd

df = pd.read_csv("titanic.csv")

dfr = df.drop(['Name','PassengerId','SibSp','Parch','Cabin','Embarked','Ticket'],axis='columns')
# print(dfr.head())


# print(X_train)


from sklearn.preprocessing import LabelEncoder

le_Sex= LabelEncoder()




dfr['Sex_n']=le_Sex.fit_transform(dfr['Sex'])

# print(dfr.head())

dfr_n = dfr.drop(['Sex'],axis="columns")
# print(dfr_n)

X=dfr_n[['Pclass','Age','Fare','Sex_n']]

Y=dfr_n['Survived']

from sklearn.model_selection import train_test_split

X_train , X_test , y_train , y_test = train_test_split(X,Y,test_size=0.1)

from sklearn import tree

model = tree.DecisionTreeClassifier()
model.fit(X_train, y_train)

# print(model.score(X_test,y_test))

print(X_test)
print(y_test)

print(model.predict(X_test))






