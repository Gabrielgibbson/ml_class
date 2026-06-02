import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

df = pd.read_csv('student_dataset_10000_rows.csv')
# pd.set_option('display.max_rows', None)
# pd.set_option('display.max_columns', None)
df.dropna()
# print(df.info())
print(df.corr(numeric_only=True))

X = df.drop("placement_status", axis=1)
y = df["exam_score"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=100)
model = LinearRegression()
model.fit(X, y)
predictions = model.predict(X_test)
error = mean_absolute_error(y_test, predictions)
print(error)
print(predictions)
print(y_test)