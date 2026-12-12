
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==========================================
# 1. LEXIMI I DATASET-AVE
# ==========================================

print("Duke lexuar dataset-at...")

try:
    train_df = pd.read_csv("train.csv")
    test_df = pd.read_csv("test.csv")
except FileNotFoundError:
    print("Gabim: train.csv ose test.csv nuk u gjet!")
    print("Vendosi te njejten folder me titanic.py.")
    raise SystemExit

print("\nTrain dataset:")
print(train_df.head())

print("\nTest dataset:")
print(test_df.head())

print("\nInformacionet e train dataset:")
print(train_df.info())

print("\nDimensionet:")
print("Train:", train_df.shape)
print("Test:", test_df.shape)


# ==========================================
# 2. ANALIZA E TE DHENAVE
# ==========================================

print("\nVlerat qe mungojne ne train:")
print(train_df.isnull().sum())

print("\nStatistikat:")
print(train_df.describe())


# ==========================================
# 3. VIZUALIZIMI I TE DHENAVE
# ==========================================

sns.set_theme(style="whitegrid")

# Sa pasagjere mbijetuan?
plt.figure(figsize=(6, 4))
sns.countplot(data=train_df, x="Survived")
plt.title("Numri i pasagjereve qe mbijetuan")
plt.xlabel("Survived (0 = Jo, 1 = Po)")
plt.ylabel("Numri")
plt.tight_layout()
plt.savefig("survival_count.png")
plt.show()

# Mbijetesa sipas gjinise
plt.figure(figsize=(6, 4))
sns.countplot(data=train_df, x="Sex", hue="Survived")
plt.title("Mbijetesa sipas gjinise")
plt.xlabel("Gjinia")
plt.ylabel("Numri")
plt.tight_layout()
plt.savefig("survival_gender.png")
plt.show()

# Mbijetesa sipas klases
plt.figure(figsize=(6, 4))
sns.countplot(data=train_df, x="Pclass", hue="Survived")
plt.title("Mbijetesa sipas klases")
plt.xlabel("Klasa")
plt.ylabel("Numri")
plt.tight_layout()
plt.savefig("survival_class.png")
plt.show()

# Shperndarja e moshes
plt.figure(figsize=(8, 4))
sns.histplot(data=train_df, x="Age", hue="Survived", bins=30)
plt.title("Shperndarja e moshes sipas mbijeteses")
plt.tight_layout()
plt.savefig("age_distribution.png")
plt.show()


# ==========================================
# 4. PERGATITJA E TE DHENAVE
# ==========================================

# Kolonat qe do te perdoren per Machine Learning
features = ["Pclass", "Sex", "Age", "SibSp",
            "Parch", "Fare", "Embarked"]

X = train_df[features].copy()
y = train_df["Survived"].copy()

# Per test dataset perdorim te njejtat kolona
X_test = test_df[features].copy()

# Bashkojme perkohesisht te dhenat per pastrim
combined = pd.concat([X, X_test], ignore_index=True)

# Plotesimi i vlerave qe mungojne
combined["Age"] = combined["Age"].fillna(
    combined["Age"].median()
)

combined["Fare"] = combined["Fare"].fillna(
    combined["Fare"].median()
)

combined["Embarked"] = combined["Embarked"].fillna(
    combined["Embarked"].mode()[0]
)

# Shnderrimi i tekstit ne numra
combined = pd.get_dummies(
    combined,
    columns=["Sex", "Embarked"],
    dtype=int
)

# Ndarja perseri ne train dhe test
X = combined.iloc[:len(X)].copy()
X_test = combined.iloc[len(X):].copy()

print("\nTe dhenat pas pastrimit:")
print(X.head())


# ==========================================
# 5. NDARJA E TRAIN DHE VALIDATION
# ==========================================

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTrain:", X_train.shape)
print("Validation:", X_val.shape)


# ==========================================
# 6. KRIJIMI I MACHINE LEARNING MODEL
# ==========================================

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=6,
    random_state=42,
    min_samples_split=5
)

print("\nDuke trajnuar modelin...")

model.fit(X_train, y_train)

print("Modeli u trajnua me sukses!")


# ==========================================
# 7. TESTIMI I MODELIT
# ==========================================

y_pred = model.predict(X_val)

accuracy = accuracy_score(y_val, y_pred)

print("\n================================")
print("REZULTATET E MODELIT")
print("================================")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_val, y_pred))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_val, y_pred)
print(cm)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Parashikimi")
plt.ylabel("Vlera reale")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()


# ==========================================
# 8. RENDESIA E KARAKTERISTIKAVE
# ==========================================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nRendesia e karakteristikave:")
print(importance)

plt.figure(figsize=(9, 5))
sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)
plt.title("Feature Importance")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.show()


# ==========================================
# 9. TRAJNIMI FINAL ME TE GJITHA TRAIN DATA
# ==========================================

final_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=6,
    random_state=42,
    min_samples_split=5
)

final_model.fit(X, y)


# ==========================================
# 10. PARASHIKIMET PER TEST.CSV
# ==========================================

test_predictions = final_model.predict(X_test)

submission = pd.DataFrame({
    "PassengerId": test_df["PassengerId"],
    "Survived": test_predictions
})

submission.to_csv("submission.csv", index=False)

print("\nParashikimet u ruajten ne submission.csv!")
print(submission.head())

print("\n================================")
print("PROJEKTI TITANIC PERFUNDOI!")
print("================================")
