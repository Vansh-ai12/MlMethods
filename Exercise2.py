import pandas as pd
from sklearn.datasets import load_digits
digits = load_digits()

print(dir(digits))

# print(digits.target)
# print(digits.feature_names)

df =pd.DataFrame(digits.data, columns=digits.feature_names)
# print(df.head())



# print(df.head())

from sklearn.model_selection import train_test_split

X_train , X_test, y_train, y_test = train_test_split(df,digits.target, test_size=0.2)


from sklearn.svm import SVC

model = SVC(kernel='rbf')

model.fit(X_train,y_train)

print(model.score(X_test,y_test))




