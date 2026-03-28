# -*- coding: utf-8 -*-
"""
Created on Sat Mar 28 15:05:48 2026

@author: student
"""
import torch
import torch.nn as nn
import pandas as pd # библиотека pandas нужна для работы с данными
import matplotlib.pyplot as plt # matplotlib для построения графиков
import numpy as np # numpy для работы с векторами и матрицами
import math as M
import torch 
from random import randint

l = randint(1,10)
s = torch.tensor([l],dtype=torch.float32)
n = s**2
m = n * randint(1,10)
out = m.mean()
print(m) 
print(out)

df = pd.read_csv('D:/Users/vvv4/data.csv')

print(df.head())

def neuron(w,x):
    if((w[1]*x[0]+w[2]*x[1]+w[0])>=0):
        predict = 1
    else: 
        predict = -1
    return predict

X = torch.Tensor(df.iloc[:, [0, 2]].values)
y = df.iloc[:, 4].values
y = torch.Tensor(np.where(y == "Iris-setosa", 1, 0))

linear = nn.Linear(2, 1)
print ('w: ', linear.weight)
print ('b: ', linear.bias)
lossFn = nn.MSELoss() # MSE - среднеквадратичная ошибка, вычисляется как sqrt(sum(y^2 - yp^2))
optimizer = torch.optim.SGD(linear.parameters(), lr=0.01) # lr - скорость обучения
# yp = linear(X)
# loss = lossFn(yp, y)
# print('Ошибка: ', loss.item())
# print ('dL/dw: ', linear.weight.grad) 
# print ('dL/db: ', linear.bias.grad)
# optimizer.step()

sum_err = 0
for i in range(0,100):
    pred = linear(X)
    loss = lossFn(pred, y)
    
    print('Ошибка на ' + str(i+1) + ' итерации: ', loss.item())
    print(sum_err)
    loss.backward()
    optimizer.step()

pred = linear(X)
yp = np.where(pred >0.5, 1, 0)
sum_err = sum((y - yp))
