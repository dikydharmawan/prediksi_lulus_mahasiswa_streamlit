import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report
import pickle

# 1. Load Data
df = pd.read_csv("Dataset_Mahasiswa_Kehadiran_Aktivitas_IPK.csv")

# 2. Preprocessing
X = df.drop(columns=['Nama', 'Status Akademik'])
y = df['Status Akademik'].apply(lambda x: 1 if x == 'Lulus' else 0) # 1: Lulus, 0: Tidak Lulus

# Define columns
numerical_cols = ['Umur', 'Kehadiran (%)', 'Partisipasi Diskusi (skor)', 'Nilai Tugas (rata-rata)', 'Aktivitas E-Learning (skor)', 'IPK']
categorical_cols = ['Jenis Kelamin', 'Status Menikah']

# Create preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ],
    remainder='passthrough'
)

# 3. Model Training Pipeline
# Menggunakan K-Nearest Neighbors Classifier
knn_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                            ('classifier', KNeighborsClassifier(n_neighbors=5))])

# Split data (optional for full training, but good practice)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Fit the model
knn_pipeline.fit(X_train, y_train)

# 4. Evaluation (optional, for checking performance)
y_pred = knn_pipeline.predict(X_test)
print("Classification Report:")
print(classification_report(y_test, y_pred))

# 5. Save the trained pipeline
# Menyimpan seluruh pipeline untuk digunakan di Streamlit
filename = 'knn_pipeline.pkl'
with open(filename, 'wb') as file:
    pickle.dump(knn_pipeline, file)

print(f"\nModel dan Preprocessor (Pipeline) berhasil disimpan sebagai '{filename}'")

# Tambahan: Menyimpan daftar nama fitur setelah one-hot encoding
# Ini penting untuk memastikan urutan input di Streamlit sesuai dengan model
# Kita akan ekstrak nama fitur dari preprocessor
ohe_feature_names = knn_pipeline['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
final_features = numerical_cols + list(ohe_feature_names)

with open('feature_names.pkl', 'wb') as file:
    pickle.dump(final_features, file)
    
print(f"Daftar nama fitur berhasil disimpan sebagai 'feature_names.pkl'")