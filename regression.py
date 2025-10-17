import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import linear_model

import pickle
#pickle is to convert this model into a file to use anywhere we want

df = pd.read_csv(r'C:\Users\HP\OneDrive\Desktop\homeprices.csv')
# plt.xlabel('Area(sq ft.)')
# plt.ylabel('Price(US$)')
# plt.scatter(df.area, df.price, color='red', marker='+')
# plt.show()

reg = linear_model.LinearRegression()

reg.fit(df[['area']] , df.price)

# print(reg.predict([[3300]]))

# print(reg.coef_)#it prints the slope that is m of linear regression of line

# print(reg.intercept_)

d = pd.read_csv(r'C:\Users\HP\OneDrive\Desktop\areas.csv')

# print(reg.predict(d))#it takes the dataframe and predict the value of pricwes acc to their vakues of area

with open('model_pickle.pkl','wb') as f:
    pickle.dump(reg,f)
#Linear regression model saved in f

with open('model_pickle.pkl','rb') as f:
    mp = pickle.load(f)
    # print(mp.predict([[5000]]))


#joblib for model that is more efficient on objects that
#carry large number of numpy arrays internally

import joblib

joblib.dump(reg,'model_joblib')

mj = joblib.load('model_joblib')

print(mj.predict([[5000]]))

print(mj.coef_)

print(mj.intercept_)
