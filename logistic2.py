#MultiClass classfication

import matplotlib.pyplot as plt

from sklearn.datasets import load_digits #A dataset to practicce

digits = load_digits()
# 
# print(digits.data[0])

# plt.gray()
# # plt.matshow(digits.images[1])#shows the image of dataset blurry

# for i in range(5):
#     plt.matshow(digits.images[i])
# plt.show()

# print(digits.target[0:5])
# 

from sklearn.model_selection import train_test_split

X_train , X_test , y_train , y_test = train_test_split(digits.data , digits.target , test_size=0.2)

# print(X_train)

from sklearn.linear_model import LogisticRegression

model = LogisticRegression()

model.fit(X_train , y_train)

# print(model.score(X_test,y_test))

# print(model.predict(digits.data[[67]]))


# print(model.predict(digits.data[0:5]))

#to feel the accuracy of model we need confusion matrix

y_predicted = model.predict(X_test)
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test,y_predicted)

# print(cm)

import seaborn as sn

plt.figure(figsize= (10,7))
sn.heatmap(cm,annot=True)
plt.xlabel('Predicted')
plt.ylabel('Truth')
plt.show()



