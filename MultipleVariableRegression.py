#Multiple Variables in Regression
#price = m1*area +  m2*bedrooms + m3*age + b where b is intercept
import pandas as pd
import math
import numpy as np

#to convert words written in number to number
from word2number import w2n
#and then
#d.experience = d.experience.apply(w2n.word_to_num)#lets say if experience was given in such a way then we do this

from sklearn import linear_model
#data set contains house area , age ,  bedrooms and based on this we wanna predict home prices which kind looked linear from dataset
df  =  pd.read_csv(r"C:\Users\HP\OneDrive\Desktop\Homeprices2.csv")

median_bedrooms = math.floor(df.bedrooms.median())

df.bedrooms =  df.bedrooms.fillna(median_bedrooms)

# print(df)

reg = linear_model.LinearRegression()
reg.fit(df[['area' , 'bedrooms', 'age']],df.price)
#here area,bedrooms,age are independant variables and price is dependant

# print(reg.coef_)

# print(reg.intercept_)

print(reg.predict([[3000,3,40]]))#predicting price of 3000 sqft area , 3 bedrooms and 40yrs old



