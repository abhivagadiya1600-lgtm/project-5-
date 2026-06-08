import pandas as pd

df = pd.read_excel("telcom_data (2).xlsx")

print("Shape:", df.shape)

print("\nNumerical Summary:")
print(df.describe())

print("\nCategorical Summary:")
print(df.describe(include='object'))
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_excel("telcom_data (2).xlsx")

plt.figure(figsize=(12,6))
sns.heatmap(df.isnull(), cbar=False)
plt.title("Missing Values")
plt.show()
print(df.columns.tolist())
print(df["Churn"].value_counts())
import seaborn as sns
import matplotlib.pyplot as plt

sns.countplot(x="Churn", data=df)
plt.show()
df.drop_duplicates(inplace=True)

df.fillna(df.median(numeric_only=True), inplace=True)

df.fillna("Unknown", inplace=True)
print(df.isnull().sum().sum())
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col].astype(str))
    from sklearn.model_selection import train_test_split

X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier()

model.fit(X_train, y_train)

predictions = model.predict(X_test)
from sklearn.metrics import accuracy_score, classification_report

print("Accuracy:")
print(accuracy_score(y_test, predictions))

print("\nReport:")
print(classification_report(y_test, predictions))
import pandas as pd

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print(importance.head(10))
