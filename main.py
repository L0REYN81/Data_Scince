import pandas as pd
import numpy as np
from sklearn import linear_model
import matplotlib.pyplot as plt

df = pd.read_csv('canada_per_capita_income.csv') #--чтение файла
df = df.rename(columns={'per capita income (US$)': 'per'})#--Пререиминовывваем колонку
print(df)

#--Постороение графика Оси X y
plt.xlabel('year')
plt.ylabel('per capita income (US$)')

#--Строим точечный график и показываем его на экране
plt.scatter(df.year,df.per,color='red',marker='+')
plt.show()

#--Удаляем 2 столбец с доходом
year = df.drop('per',axis='columns')
print(year)

#--Удаляенм 1 столбец с годом
price =  df.drop('year',axis='columns')
print(price)

'''LinearRegression() — создаёт объект линейной регрессии.
   fit(year, price) — обучает модель:
   модель ищет зависимость между годом (year) и ценой (price).
'''
reg = linear_model.LinearRegression()
reg.fit(year,price)

print(reg.predict([[2020]]))
'''
просим модель предсказать доход на 2020 год.
Внутри модель использует формулу: price = m * year + b
'''
print(reg.coef_)
print(reg.intercept_)

print(reg.predict([[2025]]))