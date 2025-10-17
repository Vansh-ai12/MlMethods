import pandas as pd
import matplotlib.pyplot as plt

df  = pd.read_csv("carprices.csv")

# print(df)


# plt.scatter(df['Mileage'],df['Sell Price($)'])

# plt.scatter(df['Age(yrs)'],df['Sell Price($)'])

# plt.show()

X = df[['Mileage','Age(yrs)']]
Y = df['Sell Price($)']

# print(Y)

from sklearn.model_selection import train_test_split

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2)#If we give inside a random_state=10 , it will gives always the same data in training and testing

# print(len(X_train))

#print(X_train)

from sklearn.linear_model import LinearRegression

clf = LinearRegression()

clf.fit(X_train,Y_train)

print(clf.predict(X_test))

print(Y_test)

print(clf.score(X_test,Y_test))









