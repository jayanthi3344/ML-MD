import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

#step1:Load the dataset
print("DATA VALIDATION AND DIMENSIONALITY REDUCTION")
print("-" * 50)
file_path = "dataset.csv"

try:
    # Skip the descriptive title row and use the second row as header
    df = pd.read_csv(file_path, skiprows=1)
    # Strip any leading/trailing whitespace from column names
    df.columns = df.columns.str.strip()
    print("\nDataset loaded successfully!")
except FileNotFoundError:
    print("\nError: Dataset file not found!")
    print("Please place dataset.csv in the project folder.")
    raise SystemExit

#step2:DISPLAY DATASET INFORMATION
print("\nOriginal Dataset:")
print(df.head())
print("\nDataset Shape:", df.shape)
print("\nColumn Data Types:")
print(df.dtypes)

#step3:DATA VALIDATION
print("\nDATA VALIDATION")
print("-" * 50)

#check duplicate column names
if not df.columns.is_unique:
    raise ValueError("Duplicate column names detected!")

#Check whether all columns are numerical
if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in df.dtypes):
    raise TypeError("All columns must contain numerical data!")

#check for missing values
if df.isnull().values.any():
    raise ValueError("Missing values detected in the dataset!")

#check for infinite values
if not np.isfinite(df.to_numpy()).all():
    raise ValueError("Infinite values detected in the dataset!")

print("Data validation completed successfully!")
print("All columns contain valid numerical data.")

#step4:FEATURE SCALING
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)
print("\nFeature Scaling completed!")

#step5:APPLY PCA
pca = PCA(n_components=0.95)
reduced_data = pca.fit_transform(scaled_data)
print("\nPCA applied successfully!")

#step6:DISPLAY PCA RESULTS
print("\nDIMENSIONALITY REDUCTION RESULTS")
print("-" * 50)
print("Original Number of Features:", df.shape[1])
print("Reduced Number of Features:", reduced_data.shape[1])
print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)
print("\nCumulative Explained Variance:")
print(np.sum(pca.explained_variance_ratio_))
print("\nVariance Preserved: {:.2f}%".format(np.sum(pca.explained_variance_ratio_) * 100))

#Step 7: CREATE TRANSFORMED DATAFRAME
column = [f"Principal_Component_{i+1}" for i in range(reduced_data.shape[1])]
reduction_df = pd.DataFrame(data=reduced_data, columns=column)
print("\nTransformed Dataset:")
print(reduction_df.head())

#Step 8: SAVE THE OUTPUT
reduction_df.to_csv("pca_output.csv", index=False)
print("\nTransformed dataset saved as pca_output.csv")
print("\nPROGRAM EXECUTED SUCCESSFULLY!")
