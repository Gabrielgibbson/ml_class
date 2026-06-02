import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error, accuracy_score

# 'rooms': [1,2,3,4,5,6,7,8],

# Abk = 0
# Lekki = 1
# Ikeja = 2

data = {
  'rooms': [3,1,2,3,7,8,4,6],
  'city': [0, 1, 1, 2, 0, 0, 1, 2],
  'price': [100,150,200,250,320,360,410,450]
}

df = pd.DataFrame(data)

X = df[['rooms','city']]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=40)
model = LinearRegression()
model.fit(X, y)
predictions = model.predict(X_test)
error = mean_absolute_error(y_test, predictions)
# accuracy = accuracy_score(y_test, predictions)
print(f"Our prediction is off by average of {error}")
print(predictions)
print(y_test)


rent = {
  'rooms': 10,
  'city': 1
}

new_rent = pd.DataFrame([rent])

new = model.predict(new_rent)
print(new)