import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import numpy as np
import matplotlib.pyplot as plt

#replace the dataset file path
file_path = "C:\\Users\\asus1\\PycharmProjects\\CODING-SAMURAI-INTERNSHIP-TASK\\TASK 2 LINEAR REGRESSION ON SIMPLE DATASET\\Sales Dataset.xlsx"

#loading the dataset into dataframe using pandas & displaying the dataframe
df = pd.read_excel(file_path)
print("\n dataframe \n",df)

#summary statistics of sales dataset
print("\n summary statistics of sales dataset \n",df.describe())

#loading data in columns
x= df["TV"].values
y= df["Sales"].values

#plotting the data with pandas
plt.scatter(x, y, color = "blue", label="Ad Data ")
plt.title("sales based on TV ads ")
plt.xlabel("TV")
plt.ylabel("Sales")
plt.legend()
plt.show()

#convert x and y variables to numpy array (numeric dtypes)
x= np.array(x, dtype=float)
y= np.array(y, dtype=float)

#use scikit-learn algorithms , .fit to train data and .predict to test data to get predictions
lreg = LinearRegression()
lreg.fit(x.reshape(-1,1),y)

#Get the straight line y= mx+b , m(slope), b(intercept)
m = lreg.coef_[0]
b = lreg.intercept_

#plot the regression line , generate x and y values
x_fit = np.linspace(x.min(), x.max(), 100) # generate array of 100 spaced points from max and min x value
y_fit = m * x_fit + b

#Plot original data and the regression line
plt.scatter(x, y, color="blue", label="Data")
plt.plot(x_fit, y_fit, color="green",linewidth=2, label="Linear Regression")
plt.xlabel("TV")
plt.ylabel("Sales")
plt.title("Sales based on TV ads with Residuals")
plt.legend()
plt.show()

#predicting values TV=60
predict_sales = m * 60+ b
#using format method(), to store float variable into string during run time, instead of concatenate
print(f"Predicted Ad sales for TV=60:{predict_sales}")

#Mean squared error
#predicts y for each individual value on linear reg model , since x is in 1D converts them into 2D , -1 reads length of x and reshapes
y_predict_mod = lreg.predict(x.reshape(-1,1))
#predicts MSE btn original value and predicted value
MSE = mean_squared_error(y ,y_predict_mod)
print(f"initial MSE :{MSE :4f}")

#compare the scatter graph original v/s predicted
plt.scatter(x, y, label= " Original Ad Data ", color= "red")
plt.plot(x ,y_predict_mod, color= "green", label="Regression line")
plt.scatter( 60, predict_sales, color="blue", marker="*" , s=100, label="predicted value at TV=60 ")
plt.xlabel("TV")
plt.ylabel("Sales")
plt.legend()
plt.show()

# Gradient descendent
# optimize m and b value to minimize the error, so initializing m and b value=0
#after each iterations gradient values m and b will be updated
grad_m = 0.0
grad_b =0.0
learning_rate = 1e-5
epochs = 10000
n = len(x)

#iteration
for i in range(epochs):
    y_pred = m * x + b
    #partial derivatives of mean squared loss fun for minimizing m and b value.
    Dr_m = (-2/n) * np.sum(x * (y - y_pred))
    Dr_b = (-2/n) * np.sum(y - y_pred )
    #update the error value
    m -= learning_rate * Dr_m
    b -= learning_rate * Dr_b
    #for each 1000 iterations update
    if i % 1000 == 0:
        MSE_grad = np.mean((y - y_pred) ** 2)
        print(f"iteration {i} : MSE = {MSE_grad}\n")

#Optimized values grad_m and grad_b after gradient descent
print(f"Optimized Slope: {m}\n")
print(f"optimized intercept: {b}\n")

# Plot initial and optimized regression lines
plt.scatter(x, y, label='original Data', color='blue')
plt.plot(x_fit, y_fit, color='green', linewidth=2, label='Initial Regression')
y_fit_grad = m * x_fit + b
plt.plot(x_fit, y_fit_grad, color='orange', linewidth=2, label='Optimize Grad descendent')
plt.xlabel("TV")
plt.ylabel("Sales")
plt.title("Comparison of final predicted and minimized MSE Regression Lines")
plt.legend()
plt.show()