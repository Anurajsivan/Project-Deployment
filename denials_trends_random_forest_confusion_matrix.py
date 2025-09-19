from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
import plotly.express as px
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load Data
df = pd.read_csv("opentask_clean.csv")

TARGET = "Task_Type"
df = df.dropna(subset=[TARGET])

X = df.drop(TARGET, axis=1)
y = df[TARGET]

value_counts = y.value_counts()
to_keep = value_counts[value_counts > 1].index
mask = y.isin(to_keep)
X = X[mask].reset_index(drop=True)
y = y[mask].reset_index(drop=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

categorical_cols = X_train.select_dtypes(include=["object"]).columns.tolist()
numeric_cols = X_train.select_dtypes(exclude=["object"]).columns.tolist()

# Impute and Ordinal Encode categoricals
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
        ]), categorical_cols),
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ]), numeric_cols)
    ]
)

clf = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=50,
        max_depth=8,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    ))
])

clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("Classification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred, labels=clf.classes_)
class_counts = y_test.value_counts()

# pick top 15 frequent classes
top_classes = class_counts.index[:15]
mask = np.isin(clf.classes_, top_classes)

plt.figure(figsize=(10, 8))
sns.heatmap(cm[mask][:, mask], annot=True, fmt="d", cmap="Blues",
            xticklabels=np.array(clf.classes_)[mask],
            yticklabels=np.array(clf.classes_)[mask])
plt.title("Confusion Matrix (Top 15 Classes)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# Unsupervised: Cluster Task Types
task_features = ["Task_Type", "Task_Subgrouping_1", "Task_Status", "Priority"]
task_data = df[task_features].fillna("Missing")

encoder = OrdinalEncoder()
task_encoded = encoder.fit_transform(task_data)

scaler = StandardScaler()
task_scaled = scaler.fit_transform(task_encoded)

pca = PCA(n_components=2)
task_pca = pca.fit_transform(task_scaled)

kmeans = KMeans(n_clusters=8, random_state=42)
clusters = kmeans.fit_predict(task_pca)

plt.figure(figsize=(8,6))
sns.scatterplot(x=task_pca[:,0], y=task_pca[:,1], hue=clusters, palette="tab10")
plt.title("Task Clusters via PCA")
plt.show()

sns.countplot(x=clusters, palette="Set2")
plt.title("Number of Tasks per Cluster")
plt.xlabel("Cluster")
plt.ylabel("Task Count")
plt.show()

df_clustered = df.copy()
df_clustered["Cluster"] = clusters
summary = df_clustered.groupby("Cluster")[["Task_Type", "Task_Status", "Priority"]].agg(
    lambda x: x.value_counts().index[0] if not x.value_counts().empty else "Missing"
)
print(summary)

tsne = TSNE(n_components=2, random_state=42)
task_tsne = tsne.fit_transform(task_scaled)

sns.scatterplot(x=task_tsne[:,0], y=task_tsne[:,1], hue=clusters, palette="tab10")
plt.title("Task Clusters via t-SNE")
plt.show()