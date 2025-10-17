#We need a exact parameters to make a model work with highest accuracy
from sklearn import svm, datasets
import numpy as np
from sklearn.model_selection import cross_val_score
iris = datasets.load_iris()

import pandas as pd

df  = pd.DataFrame(iris.data,columns=iris.feature_names)

df['flower'] = iris.target

df['flower'] = df['flower'].apply(lambda x: iris.target_names[x])

# from sklearn.model_selection import train_test_split
# X_train , X_test , y_train , y_test = train_test_split(iris.data, iris.target, test_size=0.3)

# model = svm.SVC(kernel='rbf' , C=10 , gamma='auto')

# model.fit(X_train, y_train)
# print(model.score(X_test,y_test))

#We can use KFolds cross Validation like crossValScore method to obtain score of each folds iteration and 
#then averaging them up to get optimum and best model but its too manual

# kernels = ['rbf', 'linear']
# C=[1,10,20]
# avg_scores = {}
# for kval in kernels:
#     for cval in C:
#         cv_scores=cross_val_score(svm.SVC(kernel=kval,C=cval , gamma='auto'),iris.data,iris.target , cv=5)
#         avg_scores[kval+ "_" +str(cval)]=np.average(cv_scores)
# print(avg_scores)
#This way is one of method for optimed way but it takes a lot iteration for many options of paranmeters

#The best method is GridSearchCV which is an API and can be used to select best model
#it uses K-Folds Cross Validation as well
from sklearn.model_selection import GridSearchCV

# clf = GridSearchCV(svm.SVC(gamma='auto'),{
#     'C':[1,10,20],
#     'kernel':['rbf','linear']
# } , cv=5,return_train_score=False)
# clf.fit(iris.data,iris.target)
# df = pd.DataFrame(clf.cv_results_)

# d = df[['param_C' , 'param_kernel' , 'mean_test_score']]
# # print(d)

# print(clf.best_score_)

# print(clf.best_params_)

#Randomisez SearchCV
#here w ehave limited iteration as mentioned and that will be random
# from sklearn.model_selection import RandomizedSearchCV

# rs=RandomizedSearchCV(svm.SVC(gamma="auto"),{
#     'C':[1,10,20],
#     'kernel':['rbf','linear']
# },cv=5,return_train_score=False, n_iter=2)

# rs.fit(X_train , y_train)

# dt=pd.DataFrame(rs.cv_results_)

# print(dt)


#How to chose best model

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

model_params = {
    'svm':{
        'model':svm.SVC(gamma='auto'),
        'params':{
            'C':[1,10,20],
            'kernel':['rbf','linear']
        }
    },
    'random-forest':{
        'model':RandomForestClassifier(),
        'params':{
            'n_estimators':[1,5,10]
        }
    },
    'logistic_regression':{
        'model':LogisticRegression(solver='liblinear',multi_class='auto'),
        'params':{
            'C':[1,5,10]
        }
    }
}

scores=[]
for model_name , mp in model_params.items():
    clf=GridSearchCV(mp['model'],mp['params'],cv=5,return_train_score=False)
    clf.fit(iris.data,iris.target)
    scores.append({
        'model':model_name,
        'best_score':clf.best_score_,
        'best_params':clf.best_params_
    })
df = pd.DataFrame(scores,columns=['model','best_score','best_params'])
print(df)


