import pandas as pd

df = pd.read_csv("spam.csv")

# print(df.head())

df['spam'] = df['Category'].apply(lambda x: 1 if x=='spam' else 0)
#it gives 1 on spam else ham to zero
# print(df.head())

from sklearn.model_selection import train_test_split
X_train, X_test , y_train , y_test = train_test_split(df.Message , df.spam, test_size=0.25)

#The message column has like disinct types of messages which cant be categorised directly based on finite even though

#this categorises based on common words as seperate features and then converts into number
from sklearn.feature_extraction.text import CountVectorizer
# v=CountVectorizer()
# X_train_count = v.fit_transform(X_train.values)#it counts the number of common words per message


# # print(X_train_count.toarray()[:1000])


#Bernouli Naive bayes is used when our features not targte are 0 or 1

#Multinomial Naive Bayes is used when we have discrete dataa(eg movie
#ratings ranging from 1 and 5 as each rating will have certain frequency
#to represent).In test learnng we have count ogf each word to predict the 
#class or label

#Gaussian Naive Bayes is because of the assumptions of the normal distribution
#Gausian Naive Bayes is used in cases when all our features are continous
#ex- in Iris Dataset features are sepal width , petal width , sepal length
#petal length. So its features can have different values in data set as width and
#length can vary. We cant represent features in terms of their occurences
#this means data is Continous

from sklearn.naive_bayes import MultinomialNB

# model  = MultinomialNB()

# model.fit(X_train_count,y_train)

emails = {
    "Hey mohan , how are you doing? , are you fine there",
    "Upto 20% discount on parking , exclusive offer just for you. Dont miss this reward"
}

# email_counts = v.transform(emails)
# print(model.predict(email_counts))

# X_test_count =  v.transform(X_test)
# print(model.score(X_test_count,y_test))

#we are applying transformation individually on data but we can use pipeline as well


from sklearn.pipeline import Pipeline

clf = Pipeline([
    ('vectorizer',CountVectorizer()),
    ('nb',MultinomialNB())
])
#we used api to directly create model

clf.fit(X_train, y_train)

# print(clf.score(X_test,y_test))

print(clf.predict(emails))


