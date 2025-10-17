import pandas as pd
#One Hot Encoding is to understand variable parameters for a model to be trained
df = pd.read_csv(r"C:\Users\HP\OneDrive\Desktop\homeprices3.csv")

# print(df.head())

dummies = pd.get_dummies(df.town)

# print(dummies)

merged = pd.concat([df,dummies],axis='columns')#this is to concatenate two data frames and axis tell on what basis

# print(merged)

final = merged.drop(['town','west windsor'],axis='columns')
#we drop here town column because it was not needed
#we dropped here west windor dummie column because of dummy trap google it.

# print(final)

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression

model = LinearRegression()

X=final.drop('price',axis='columns')

# print(X)

# y = final.price

# print(y)

# model.fit(X,y)#trainig your model

# print(model.predict([[2800,0,1]]))
# #we wanted to prdict prices of town=robinville which is 1 and in that case monroe would be 0

# print(model.predict([[3400,0,0]]))
# #this is of westwindsor which we dropped which will be atained on 0,0

# print(model.score(X,y))
#If you want to know how accurate your model is
#its giving around 95.7 percent accuracy


#One Hot Encoding main code starts from here

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

dfle = df

dfle.town=le.fit_transform(dfle.town)

# print(dfle)#all town categories converted into integer


X = dfle[['town','area']].values

# print(X)

y = dfle.price

from sklearn.preprocessing import OneHotEncoder

# ColumnTransformer replaces categorical_features=[0]
ct = ColumnTransformer(
    transformers=[
        ('encoder', OneHotEncoder(), [0])  # 0 = 'town' column
    ],
    remainder='passthrough'  # keep 'area' column
)
#this is to make dummy variabels and column is specified in it

X_t=ct.fit_transform(X)

# print(X_t)

X_t = X_t[:,1:] #this will take all the rows and and columns from 1 to all and drop 0 column
# print(X_t)

model.fit(X_t,y)

print(model.predict([[1,0,2800]]))


print(model.predict([[0,1,2800]]))




