#L1 and L2 regualrization
import pandas as pd

df = pd.read_csv("Melbourne_housing_FULL.csv")
# print(df.head())

# print(df.nunique())

cols_to_use = ["Suburb","Rooms","Type","Method","SellerG","Regionname","Propertycount","Distance","CouncilArea","Bedroom2","Bathroom","Car","Landsize","BuildingArea","Price"]

df = df[cols_to_use]
# print(df.head())

# print(df.isna().sum())

cols_to_fill_zero = ["Propertycount","Distance","Bedroom2","Bathroom","Car"]

df[cols_to_use] = df[cols_to_use].fillna(0)

df["Landsize"] = df["Landsize"].fillna(df.Landsize.mean())
df["BuildingArea"] = df["BuildingArea"].fillna(df.BuildingArea.mean())

# print(df.isna().sum())

df.dropna(inplace=True)


df = pd.get_dummies(df,drop_first=True)

# print(df.head())

x = df.drop("Price",axis=1)
y=df["Price"]

from sklearn.model_selection import train_test_split

X_train , X_test , y_train , y_test = train_test_split(x,y,test_size=0.3,random_state=2)

# from sklearn.linear_model import LinearRegression
# reg = LinearRegression().fit(X_train, y_train)

# print(reg.score(X_test,y_test)) Scores are pretty bad
# print(reg.score(X_train, y_train))

#Lasso Regression is L1 regularisation

from sklearn import linear_model
lasso_reg = linear_model.Lasso(alpha=50,max_iter=100, tol=0.1)

lasso_reg.fit(X_train, y_train)

# print(lasso_reg.score(X_test,y_test))
# print(lasso_reg.score(X_train,y_train))


#Ridge regression is a L2 regulatrisation

from sklearn.linear_model import Ridge

ridge_reg = Ridge(alpha=100,max_iter=100 , tol=0.1)
ridge_reg.fit(X_train, y_train)

print(ridge_reg.score(X_test,y_test))
