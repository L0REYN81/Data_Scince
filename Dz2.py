import pandas as pd
import numpy as np
from sklearn import linear_model
import matplotlib.pyplot as plt
from word2number import w2n


df = pd.read_csv('D:\\DIMA\\Jarvis\\Data Scince\\Ln2CSV\\hiring.csv')
print(df)

df.experience = df.experience.fillna('zero')
print(df)

df.experience = df.experience.apply(w2n.word_to_num)
print(df)

df['test_score(out of 10)'] = df['test_score(out of 10)'].fillna(df['test_score(out of 10)'].median())
print(df)

reg = linear_model.LinearRegression()
reg.fit(df.drop('salary($)',axis='columns'),df['salary($)'])

print(reg.coef_, reg.intercept_)

print(reg.predict([[12, 10, 10]]))
