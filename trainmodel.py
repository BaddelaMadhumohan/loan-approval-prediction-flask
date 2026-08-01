import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Load Dataset
print("Loading dataset...")
df = pd.read_csv("loan_data_new.csv")

# 2. Convert USD columns to Indian Rupees (INR)
USD_TO_INR = 83.0
df["Person Income"] = df["Person Income"] * USD_TO_INR
df["Loan Amount"] = df["Loan Amount"] * USD_TO_INR

# 3. Features & Target
X = df.drop(columns=["Loan Status"])
y = df["Loan Status"]

categorical_features = [
    "Gender",
    "Education",
    "Home Onwership",
    "Loan Intent",
    "Previous Loan",
]
numerical_features = [col for col in X.columns if col not in categorical_features]

# 4. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Build Pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)

model_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100, max_depth=12, random_state=42
            ),
        ),
    ]
)

# 6. Train and Save
model_pipeline.fit(X_train, y_train)
joblib.dump(model_pipeline, "loan_model.pkl")
print("Rupee-trained model saved successfully as 'loan_model.pkl'!")