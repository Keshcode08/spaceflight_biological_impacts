import numpy as np
import pandas as pd
from typing import Literal
from urllib.request import urlretrieve
from pybiomart import Server
from sklearn.model_selection import train_test_split
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

def remove_vivarium(metadata_df) -> pd.DataFrame:
  """
  Merge the vivarium data points into the ground control.
  """
  metadata_df['Factor Value[Spaceflight]'] = metadata_df['Factor Value[Spaceflight]'].replace({'Vivarium Control': 'Ground Control'})
  return metadata_df

def drop_lowcount(df, threshold=10):
    """
    Drops low-count genes from the DataFrame.
    Threshold: Minimum sum of counts required to keep a gene.
    """
    initial_length = len(df)

    if 'transcript' in df.columns:
        df_filtered = df[df.drop(columns=['transcript']).sum(axis=1) >= threshold]
    elif 'Unnamed: 0' in df.columns:
        df_filtered = df[df.drop(columns=['Unnamed: 0']).sum(axis=1) >= threshold]
    else:
        raise Exception("Check file format. Expected 'transcript' or 'Unnamed: 0' column.")

    final_length = len(df_filtered)
    #print(f"Dropped {initial_length - final_length} low-count genes.")

    return df_filtered

def filter_v(df, threshold=0.2):
  gene_variances = df.iloc[:, 1:].var(axis=1)
  # Filter genes by variance threshold
  filtered_data = df[gene_variances >= threshold]
  return filtered_data

def filter_cvs(df, threshold=0.5):
  # calculate coefficient of variation
  cvs=list()
  for i in range(len(df)):
    m=np.mean(df.iloc[i][1:])
    sd=np.std(df.iloc[i][1:])
    cvs.append(sd/m)
  # keep genes with cv > thresh
  indices = list()
  for i in range(len(cvs)):
    if cvs[i] > threshold:
      indices.append(i)
  return df.iloc[indices]

def filtering(data_df, remove_non_protein=False, gene_counts_threshold=None, coefficient_of_variation_threshold=None, variation_threshold=None) -> pd.DataFrame:
  """
  Apply one of the three filtering techniques - MRMR, non protein, gene counts
  """
  if remove_non_protein:
    server = Server(host='http://www.ensembl.org')
    dataset = (server.marts['ENSEMBL_MART_ENSEMBL'].datasets['mmusculus_gene_ensembl'])
    gene_info = dataset.query(attributes=['ensembl_gene_id', 'external_gene_name', 'gene_biotype'])
    filter_genes=gene_info[gene_info['Gene type'] == 'protein_coding']['Gene stable ID']
    data_df=data_df[data_df['Unnamed: 0'].isin(filter_genes)]
  if gene_counts_threshold:
    data_df = drop_lowcount(data_df, threshold=gene_counts_threshold)
  if coefficient_of_variation_threshold:
    data_df = filter_cvs(data_df, threshold=coefficient_of_variation_threshold)
  if variation_threshold:
    data_df = filter_v(data_df, threshold=variation_threshold)
  return data_df

def normalize_data(data_df) -> pd.DataFrame:
  """
  Function to normalize the data.
  """
  scaler = StandardScaler()

  # Transpose to normalize samples
  data_normalized = scaler.fit_transform(data_df.drop('Unnamed: 0', axis=1).T)
  data_normalized = pd.DataFrame(data_normalized, index=data_df.drop('Unnamed: 0', axis=1).columns).T
  data_normalized['Unnamed: 0'] = data_df['Unnamed: 0']

  return data_normalized

def kfold(model, X, y, KFold_partitions=4):
  """
  Partitions X, y to run k-fold cross-validation using the given model.

  Parameters:
  - model: Machine learning model to be used for training.
  - X: Feature matrix.
  - y: Target vector.
  - KFold_partitions: Number of folds for cross-validation.

  Returns:
  - results: Dictionary with accuracy scores for each fold.
  """
  # Initialize KFold
  kf = KFold(n_splits=KFold_partitions, shuffle=True, random_state=42)

  # Store evaluation results
  results = {'train_score': [], 'test_score': []}

  # Split data and train model on each fold
  fold = 1
  for train_index, test_index in kf.split(X):
      X_train, X_test = X.iloc[train_index], X.iloc[test_index]
      y_train, y_test = y.iloc[train_index], y.iloc[test_index]

      # Train the model on the training data
      model.fit(X_train, y_train)

      # Evaluate on training data
      train_pred = model.predict(X_train)
      train_score = accuracy_score(y_train, train_pred)  # Adjust metric as needed
      results['train_score'].append(train_score)

      # Evaluate on testing data
      test_pred = model.predict(X_test)
      test_score = accuracy_score(y_test, test_pred)  # Adjust metric as needed
      results['test_score'].append(test_score)

      # Print results for each fold
      print(f"Fold {fold} - Train Score: {train_score:.4f}, Test Score: {test_score:.4f}")
      fold += 1

  # Overall results
  print("\nAverage Train Score:", np.mean(results['train_score']))
  print("Average Test Score:", np.mean(results['test_score']))

  return results