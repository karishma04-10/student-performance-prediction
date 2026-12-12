import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load dataset
df = pd.read_csv('student-mat.csv', sep=';')

print('Dataset loaded successfully!')
print(df.head())
print('\nDataset shape:', df.shape)

# 2. Prepare features and target
# Exclude G1 and G2 to avoid using previous exam grades.
X = df.drop(columns=['G1', 'G2', 'G3'])
y = df['G3']

# 3. Identify column types
numeric_features = X.select_dtypes(include=['number']).columns.tolist()
categorical_features = X.select_dtypes(include=['object']).columns.tolist()

# 4. Preprocess data
numeric_transformer = SimpleImputer(strategy='median')
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Create and train model
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

model.fit(X_train, y_train)
print('\nModel trained successfully!')

# 7. Make predictions
y_pred = model.predict(X_test)

# 8. Evaluate model
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print('\nMODEL EVALUATION')
print('MAE:', round(mae, 2))
print('RMSE:', round(rmse, 2))
print('R2 Score:', round(r2, 2))

# 9. Visualise actual vs predicted grades
plt.figure(figsize=(7, 5))
plt.scatter(y_test, y_pred, alpha=0.7)
plt.xlabel('Actual Grades')
plt.ylabel('Predicted Grades')
plt.title('Actual vs Predicted Student Performance')
plt.tight_layout()
plt.savefig('actual_vs_predicted.png')
plt.show()

# 10. Save trained model
joblib.dump(model, 'student_performance_model.pkl')
print('\nModel saved successfully!')
