import os
import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib

print(" train.py script started")

# --- File Path ---
DATA_PATH = "data/Bengaluru_House_Data.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f" Dataset not found at {DATA_PATH}. Place it inside the 'data' folder.")

# --- Load Dataset ---
print(" Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f" Loaded {df.shape[0]} rows and {df.shape[1]} columns")

# --- Clean Data ---
df = df.dropna(subset=['size', 'total_sqft', 'bath', 'price', 'location'])

# Convert "size" to BHK
df['bhk'] = df['size'].apply(lambda x: int(str(x).split(' ')[0]) if pd.notnull(x) else None)

# Convert "total_sqft" to numeric
def convert_sqft_to_num(x):
    try:
        x = str(x)
        if '-' in x:
            vals = x.split('-')
            return (float(vals[0]) + float(vals[1])) / 2
        return float(re.findall(r"[0-9.]+", x)[0])
    except:
        return None

df['total_sqft'] = df['total_sqft'].apply(convert_sqft_to_num)
df = df[df['total_sqft'].notnull()]

# Remove outliers
df = df[(df['total_sqft'] / df['bhk']) >= 300]

# Simplify location column
df['location'] = df['location'].apply(lambda x: x.strip())
location_stats = df['location'].value_counts(ascending=False)
df['location'] = df['location'].apply(lambda x: 'other' if location_stats[x] <= 10 else x)

# --- Final dataset ---
df_model = df[['location', 'total_sqft', 'bath', 'bhk', 'price']]

# --- Split Train/Test ---
X = df_model[['location', 'total_sqft', 'bath', 'bhk']]
y = df_model['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Pipeline ---
numeric_features = ['total_sqft', 'bath', 'bhk']
categorical_features = ['location']

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numeric_features),
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
])

model = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

# --- Train ---
print("⚙ Training model...")
model.fit(X_train, y_train)
preds = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test,preds))
print(f" Model trained successfully! RMSE: {rmse:.2f} lakhs")

# --- Save model ---
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/bengaluru_price_model.pkl")
print("Model saved to model/bengaluru_price_model.pkl")
