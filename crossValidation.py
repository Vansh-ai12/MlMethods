from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
import numpy as np

from sklearn.datasets import load_digits

digits = load_digits()

# # from sklearn.model_selection import train_test_split

# # X_train, X_test,y_train, y_test = train_test_split(digits.data,digits.target,test_size=0.3)

# lr = LogisticRegression()

# # lr.fit(X_train,y_train)
# # # 
# # print(lr.score(X_test,y_test))

# svm = SVC()
# # svm.fit(X_train,y_train)
# # print(svm.score(X_test,y_test))

# rf =RandomForestClassifier()

# rf.fit(X_train,y_train)

# print(rf.score(X_test,y_test))
#K-Fold Cross Validation
from sklearn.model_selection import KFold
kf = KFold(n_splits=3)
# for train_index , test_index in kf.split([1,2,3,4,5,6,7,8,9]):
#     print(train_index,test_index)

def get_score(model,X_train,X_test,y_train,y_test):
    model.fit(X_train,y_train)
    return model.score(X_test,y_test)

from sklearn.model_selection import StratifiedGroupKFold
#Stratifies K-Fold is better than K-Fold

folds = StratifiedGroupKFold(n_splits=3)

scores_l = []

scores_svm=[]

scores_rf=[]

for train_index,test_index in kf.split(digits.data):
    X_train,X_test,y_train, y_test = digits.data[train_index],digits.data[test_index],digits.target[train_index],digits.target[test_index]
    scores_l.append(get_score(LogisticRegression(),X_train,X_test,y_train,y_test))
    scores_svm.append(get_score(SVC(),X_train,X_test,y_train,y_test))
    scores_rf.append(get_score(RandomForestClassifier(),X_train,X_test,y_train,y_test))
# print(scores_l,scores_rf,scores_svm)

#Now we wll take average of their scores and takes the best score model that is what K-Fold does

#Optimised way to do K-Folds 

from sklearn.model_selection import cross_val_score
print(cross_val_score(LogisticRegression(),digits.data,digits.target,cv=3))
#This method of cross_val_score does the similar job as K-Folds cross validation
print(cross_val_score(SVC(),digits.data,digits.target))
print(cross_val_score(RandomForestClassifier(),digits.data,digits.target))