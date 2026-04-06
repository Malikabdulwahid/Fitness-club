# ============================================================
# FITNESS CLASS ATTENDANCE PREDICTION - COMPLETE ML PIPELINE
# Dataset: fitness_class_2212.csv
# Type: Classification (attended: 0 or 1)
# ============================================================

# ─────────────────────────────────────────────────
# STEP 1: Import Libraries
# ─────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)
import joblib

# ─────────────────────────────────────────────────
# STEP 2: Load Dataset
# ─────────────────────────────────────────────────
df = pd.read_csv(r'C:\Users\hp\Desktop\Gym Fitness\fitness_class_2212.csv')

print("=" * 60)
print("STEP 2: DATASET OVERVIEW")
print("=" * 60)
print(f"Shape     : {df.shape}")
print(f"Columns   : {df.columns.tolist()}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nData Types:\n{df.dtypes}")

# ─────────────────────────────────────────────────
# STEP 3: Exploratory Data Analysis (EDA)
# ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: EXPLORATORY DATA ANALYSIS")
print("=" * 60)

print(f"\nStatistical Summary:\n{df.describe()}")
print(f"\nMissing Values:\n{df.isnull().sum()}")
print(f"\nTarget Distribution:\n{df['attended'].value_counts()}")
print(f"\nClass Balance (%):\n{df['attended'].value_counts(normalize=True)*100}")

# Plot 1: Target class distribution
plt.figure(figsize=(6, 4))
df['attended'].value_counts().plot(kind='bar', color=['#e74c3c', '#2ecc71'], edgecolor='black')
plt.title('Class Distribution: Attended vs Not Attended')
plt.xticks([0, 1], ['Not Attended (0)', 'Attended (1)'], rotation=0)
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('class_distribution.png')
plt.show()

# Plot 2: Attendance by category
plt.figure(figsize=(9, 5))
sns.countplot(x='category', hue='attended', data=df, palette='Set2')
plt.title('Attendance by Fitness Category')
plt.xlabel('Category')
plt.tight_layout()
plt.savefig('attendance_by_category.png')
plt.show()

# Plot 3: Attendance by time of day
plt.figure(figsize=(6, 4))
sns.countplot(x='time', hue='attended', data=df, palette='Set1')
plt.title('Attendance by Time (AM vs PM)')
plt.tight_layout()
plt.savefig('attendance_by_time.png')
plt.show()

# Plot 4: Weight distribution by attendance
plt.figure(figsize=(8, 5))
df[df['attended'] == 0]['weight'].dropna().hist(alpha=0.6, label='Not Attended', color='red', bins=30)
df[df['attended'] == 1]['weight'].dropna().hist(alpha=0.6, label='Attended', color='green', bins=30)
plt.title('Weight Distribution by Attendance')
plt.xlabel('Weight (kg)')
plt.legend()
plt.tight_layout()
plt.savefig('weight_distribution.png')
plt.show()

# Plot 5: Months as member vs attendance
plt.figure(figsize=(8, 5))
sns.boxplot(x='attended', y='months_as_member', data=df, palette='coolwarm')
plt.title('Months as Member vs Attendance')
plt.xticks([0, 1], ['Not Attended', 'Attended'])
plt.tight_layout()
plt.savefig('months_vs_attendance.png')
plt.show()

# ─────────────────────────────────────────────────
# STEP 4: Data Preprocessing
# ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: DATA PREPROCESSING")
print("=" * 60)

df_clean = df.copy()

# Drop booking_id (not useful for prediction)
df_clean.drop(columns=['booking_id'], inplace=True)

# --- Fix days_before: remove ' days' text and convert to int ---
df_clean['days_before'] = df_clean['days_before'].astype(str).str.replace(' days', '', regex=False).str.strip()
df_clean['days_before'] = pd.to_numeric(df_clean['days_before'], errors='coerce')
df_clean['days_before'].fillna(df_clean['days_before'].median(), inplace=True)
df_clean['days_before'] = df_clean['days_before'].astype(int)
print("Fixed 'days_before' column")

# --- Fix day_of_week inconsistencies ---
day_map = {
    'Mon': 'Monday', 'Monday': 'Monday',
    'Tue': 'Tuesday', 'Tuesday': 'Tuesday',
    'Wed': 'Wednesday', 'Wednesday': 'Wednesday',
    'Thu': 'Thursday', 'Thursday': 'Thursday',
    'Fri': 'Friday', 'Fri.': 'Friday', 'Friday': 'Friday',
    'Sat': 'Saturday', 'Saturday': 'Saturday',
    'Sun': 'Sunday', 'Sunday': 'Sunday',
}
df_clean['day_of_week'] = df_clean['day_of_week'].map(day_map)
print(f"Fixed 'day_of_week': {df_clean['day_of_week'].unique()}")

# --- Fix category: replace '-' with mode ---
mode_cat = df_clean[df_clean['category'] != '-']['category'].mode()[0]
df_clean['category'] = df_clean['category'].replace('-', mode_cat)
print(f"Fixed 'category': replaced '-' with '{mode_cat}'")

# --- Handle Missing Values ---
df_clean['weight'].fillna(df_clean['weight'].median(), inplace=True)
print(f"Filled 'weight' NaN with median: {df['weight'].median():.2f}")

print(f"\nMissing values after cleaning:\n{df_clean.isnull().sum()}")

# --- Encode Categorical Variables ---
le_time     = LabelEncoder()
le_day      = LabelEncoder()
le_category = LabelEncoder()

df_clean['time']        = le_time.fit_transform(df_clean['time'])
df_clean['day_of_week'] = le_day.fit_transform(df_clean['day_of_week'])
df_clean['category']    = le_category.fit_transform(df_clean['category'])

print("\nEncoded: time, day_of_week, category")
print(f"\ntime classes     : {le_time.classes_}")
print(f"day_of_week classes: {le_day.classes_}")
print(f"category classes : {le_category.classes_}")

# Save encoders
joblib.dump(le_time,     'le_time.pkl')
joblib.dump(le_day,      'le_day.pkl')
joblib.dump(le_category, 'le_category.pkl')

# ─────────────────────────────────────────────────
# STEP 5: Feature Engineering
# ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: FEATURE ENGINEERING")
print("=" * 60)

# New feature: loyalty tier based on membership months
df_clean['loyalty_tier'] = pd.cut(
    df_clean['months_as_member'],
    bins=[0, 6, 12, 24, 200],
    labels=[0, 1, 2, 3]
).astype(int)

# New feature: early_booking flag
df_clean['early_booking'] = (df_clean['days_before'] >= 7).astype(int)

print("New features: 'loyalty_tier', 'early_booking'")
print(df_clean.head())

# ─────────────────────────────────────────────────
# STEP 6: Train-Test Split & Scaling
# ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6: TRAIN-TEST SPLIT")
print("=" * 60)

X = df_clean.drop(columns=['attended'])
y = df_clean['attended']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set : {X_train.shape}")
print(f"Testing set  : {X_test.shape}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ─────────────────────────────────────────────────
# STEP 7: Model Training & Evaluation
# ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 7: MODEL TRAINING & EVALUATION")
print("=" * 60)

models = {
    'Logistic Regression'  : LogisticRegression(max_iter=1000),
    'K-Nearest Neighbors'  : KNeighborsClassifier(n_neighbors=5),
    'Decision Tree'        : DecisionTreeClassifier(random_state=42),
    'Random Forest'        : RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting'    : GradientBoostingClassifier(n_estimators=100, random_state=42),
    'SVM'                  : SVC(probability=True, random_state=42),
}

results = {}

for name, model in models.items():
    if name in ['Logistic Regression', 'K-Nearest Neighbors', 'SVM']:
        model.fit(X_train_scaled, y_train)
        y_pred      = model.predict(X_test_scaled)
        y_pred_prob = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred      = model.predict(X_test)
        y_pred_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_prob)

    results[name] = {'Accuracy': acc, 'ROC-AUC': auc}
    print(f"\n{name}")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  ROC-AUC  : {auc:.4f}")
    print(classification_report(y_test, y_pred, target_names=['Not Attended', 'Attended']))

# ─────────────────────────────────────────────────
# STEP 8: Model Comparison Plot
# ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 8: MODEL COMPARISON")
print("=" * 60)

results_df = pd.DataFrame(results).T.sort_values('Accuracy', ascending=False)
print(results_df)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, metric, color in zip(axes, ['Accuracy', 'ROC-AUC'], ['#3498db', '#9b59b6']):
    results_df[metric].sort_values().plot(kind='barh', ax=ax, color=color)
    ax.set_title(f'Model {metric}')
    ax.set_xlabel(metric)
    ax.set_xlim(0, 1)
plt.tight_layout()
plt.savefig('model_comparison.png')
plt.show()

# ─────────────────────────────────────────────────
# STEP 9: Best Model - Confusion Matrix & ROC
# ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 9: BEST MODEL - RANDOM FOREST")
print("=" * 60)

best_model = RandomForestClassifier(n_estimators=100, random_state=42)
best_model.fit(X_train, y_train)
y_pred_best = best_model.predict(X_test)
y_prob_best = best_model.predict_proba(X_test)[:, 1]

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Not Attended', 'Attended'],
            yticklabels=['Not Attended', 'Attended'])
plt.title('Confusion Matrix - Random Forest')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.show()

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob_best)
auc_score   = roc_auc_score(y_test, y_prob_best)
plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {auc_score:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=1.5, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Random Forest')
plt.legend()
plt.tight_layout()
plt.savefig('roc_curve.png')
plt.show()

# Feature Importance
feature_importance = pd.Series(best_model.feature_importances_, index=X.columns)
feature_importance = feature_importance.sort_values(ascending=False)
print(f"\nFeature Importances:\n{feature_importance}")

plt.figure(figsize=(9, 6))
feature_importance.plot(kind='bar', color='steelblue')
plt.title('Random Forest - Feature Importance')
plt.ylabel('Importance Score')
plt.tight_layout()
plt.savefig('feature_importance.png')
plt.show()

# ─────────────────────────────────────────────────
# STEP 10: Cross-Validation
# ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 10: CROSS-VALIDATION (5-Fold) - Random Forest")
print("=" * 60)

cv_scores = cross_val_score(best_model, X, y, cv=5, scoring='accuracy')
print(f"CV Accuracy Scores : {cv_scores}")
print(f"Mean Accuracy      : {cv_scores.mean():.4f}")
print(f"Std Dev            : {cv_scores.std():.4f}")

# ─────────────────────────────────────────────────
# STEP 11: Save Model & Artifacts
# ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 11: SAVING MODEL & ARTIFACTS")
print("=" * 60)

joblib.dump(best_model,       'fitness_model.pkl')
joblib.dump(scaler,           'fitness_scaler.pkl')
joblib.dump(list(X.columns),  'fitness_features.pkl')

print("Saved: fitness_model.pkl")
print("Saved: fitness_scaler.pkl")
print("Saved: fitness_features.pkl")
print("Saved: le_time.pkl, le_day.pkl, le_category.pkl")
print("\n✅ ML Pipeline Complete!")