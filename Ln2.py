import pandas as pd
import numpy as np
from sklearn import linear_model
import matplotlib.pyplot as plt

df = pd.read_csv('D:\\DIMA\\Jarvis\\Data Scince\\Ln2CSV\\homeprices.csv')
print(df)
print(df.price)

print(df.bedrooms.median()) # находим среднее значение bedroooms

df.bedrooms = df.bedrooms.fillna(df.bedrooms.median()) # заполняем пустые значения средним значением
print(df)

reg = linear_model.LinearRegression()
reg.fit(df.drop('price',axis='columns'),df.price)
'''удаляем столбец price и закидываем его отдельно через df.price'''

print(reg.coef_, reg.intercept_)

print(reg.predict([[3000, 3, 40]]))
print(reg.predict([[2500, 4, 5]]))