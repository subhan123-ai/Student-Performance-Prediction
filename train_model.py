import pandas as pd
import os
BASE_DIR=os.path.dirname(os.path.abspath(__file__))
file_path=os.path.join(
    BASE_DIR,
    "dataset",
    "student_data.csv"
    )
df=pd.read_csv(file_path)
print(df)
print("First Five Rows:")
print(df.head())
print("Dataset Information:")
print(df.info())
print("Dataset Description")
print(df.describe())
X=df[["Study_Hours","Attendence"]]
Y=df["Marks"]
print("Features:")
print(X)
print("Targets:")
print(Y)
import matplotlib.pyplot as plt
plt.scatter(df["Study_Hours"],df["Marks"])
plt.xlabel("Study_Hours")
plt.ylabel("Marks")
plt.title("Study_Hours vs Marks")
plt.show()
print("Dataset Shape:")
print(df.shape)
print("Missing Values:")
print(df.isnull().sum())
print("Duplicates Rows:")
print(df.duplicated().sum())
df=df.drop_duplicates()
df=df.dropna()
print(df)
X=df[["Study_Hours","Attendence"]]
Y=df["Marks"]
from sklearn.model_selection import train_test_split
X_train,X_test,Y_train,Y_test=train_test_split(
    X,Y,
    test_size=0.2,
    random_state=42
    )
print("Training Data",len(X_train))
print("Testing Data",len(X_test))
from sklearn.linear_model import LinearRegression
model=LinearRegression()
model.fit(X_train,Y_train)
print("Model Training Successful")
prediction=model.predict(X_test)
print("Actual Marks:")
print(Y_test.values)
print("Predicted Marks:")
print(prediction)
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
mae=mean_absolute_error(Y_test,prediction)
mse=mean_squared_error(Y_test,prediction)
r2=r2_score(Y_test,prediction)
print("MAE:",mae)
print("MSE:",mse)
print("R2:",r2)
result=pd.DataFrame({
    "Actual Marks":Y_test.values,
    "Predicted Marks":prediction
    })
print(result)
import pickle
with open("student_model.pk1","wb")as file:
    pickle.dump(model,file)
print("Model Saved Successfully")
with open("student_model.pk1","rb")as file:
    loaded_model=pickle.load(file)
print("Model Loaded Successfully")
study_hours=float(input("Enter Study Hours:"))
attendence=float(input("Enter Attendence:"))
new_student=pd.DataFrame({
    "Study_Hours":[study_hours],
    "Attendence":[attendence]
    })
prediction=loaded_model.predict(new_student)
print("Predicted Marks is:",prediction[0])

