import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from matplotlib import pyplot as plt


df = pd.read_csv("income.csv")

# print(df)

# plt.scatter(df['Age'],df['Income($)'])
# plt.show()
#we visualisze clusters by seeing the scatter plot


# km = KMeans(n_clusters=3)
# y_predicted = km.fit_predict(df[['Age','Income($)']])
# # print(y_predicted)

# df['cluster'] = y_predicted
# # print(df)

# df1=df[df.cluster==0]
# df2=df[df.cluster==1]
# df3=df[df.cluster==2]
# juts returning the rows with their specific clusters
# plt.scatter(df1.Age , df1['Income($)'],color='green')
# plt.scatter(df2.Age , df2['Income($)'],color="red")
# plt.scatter(df3.Age , df3['Income($)'],color="black")

# plt.xlabel('Age')
# plt.ylabel('Income ($)')
# plt.legend()
# plt.show()


scalar = MinMaxScaler()

scalar.fit(df[['Income($)']])
df['Income($)'] = scalar.transform(df[['Income($)']])

scalar.fit(df[['Age']])
df['Age']= scalar.transform(df[['Age']])
#this MinMaxScalar makes values form 0 to 1
# print(df)

km = KMeans(n_clusters=3)
y_predicted = km.fit_predict(df[['Age' , 'Income($)']])

df['cluster'] = y_predicted

# print(df)


# df1=df[df.cluster==0]
# df2=df[df.cluster==1]
# df3=df[df.cluster==2]
# # juts returning the rows with their specific clusters
# plt.scatter(df1.Age , df1['Income($)'],color='green')
# plt.scatter(df2.Age , df2['Income($)'],color="red")
# plt.scatter(df3.Age , df3['Income($)'],color="black")
# plt.scatter(km.cluster_centers_[:,0],km.cluster_centers_[:,1],color="purple" , marker="*",label="centroid")
# plt.xlabel('Age')
# plt.ylabel('Income ($)')

# plt.show()
# print(km.cluster_centers_)
#Trying to apply elbow method by Applyikng SSE(Sum of Squared Errors)
k_rng = range(1,10)
sse = []

for k in k_rng:
    km =KMeans(n_clusters=k)
    km.fit(df[['Age','Income($)']])
    sse.append(km.inertia_)
print(sse)

plt.xlabel('K')
plt.ylabel("Sum of squared error")
plt.plot(k_rng,sse)
plt.show()
