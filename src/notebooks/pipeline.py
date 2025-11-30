"""
Preprocessing Pipeline for NASA code.

Authors:
"""
import copy
from typing import Literal, Optional, List, Tuple, Dict

import numpy as np
import pandas as pd
from numpy.random import randint, uniform
from pybiomart import Server
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, make_scorer, f1_score
from sklearn.model_selection import KFold
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from typeguard import typechecked
import os


def select_dataset(dataset_type: Literal['STAR', 'RSEM', 'Normalized']) -> (pd.DataFrame, pd.DataFrame):
    """
    Returns the selected datasets as a list of pandas dataframes.
    Choices are STAR unnormalized counts, RSEM unnormalized counts, and normalized counts.
    The function checks if the dataset file exists locally; if not, it downloads the file.
    """
    # Define constants to store names of each dataset
    dataset_number = '511'
    base_url = f'https://osdr.nasa.gov/geode-py/ws/studies/OSD-{dataset_number}/download?source=datamanager&file=GLDS-'

    dataset_names = {
        'STAR': '511_rna_seq_STAR_Unnormalized_Counts',
        'RSEM': '511_rna_seq_RSEM_Unnormalized_Counts',
        'Normalized': '511_rna_seq_Normalized_Counts'
    }

    if dataset_type not in dataset_names:
        raise ValueError(f"Invalid dataset type: {dataset_type}. Choose from 'STAR', 'RSEM', 'Normalized'.")

    # Construct the filename
    file_name = f"{dataset_names[dataset_type]}.csv"
    local_file = f"GLDS-{file_name}"

    # Function to load dataset
    def load_dataset(local_path: str, download_url: str) -> pd.DataFrame:
        if os.path.exists(local_path):
            try:
                print(f"Loading dataset from local file: {local_path}")
                return pd.read_csv(local_path)
            except Exception as e:
                raise Exception(f"Error loading local dataset file {local_path}: {e}")
        else:
            try:
                print(f"Downloading dataset from URL: {download_url}")
                df = pd.read_csv(download_url)
                df.to_csv(local_path, index=False)
                print(f"Dataset saved locally as: {local_path}")
                return df
            except Exception as e:
                raise Exception(f"Error downloading dataset from {download_url}: {e}")

    # Construct the download URL
    download_url = f"{base_url}{file_name}"

    # Load the dataset
    data_df = load_dataset(local_file, download_url)

    # Loading the metadata
    metadata_file = f'../../data/s_OSD-{dataset_number}.txt'
    if not os.path.exists(metadata_file):
        raise Exception(f"Metadata file {metadata_file} does not exist on disk.")

    try:
        print(f"Loading metadata from local file: {metadata_file}")
        metadata_df = pd.read_csv(metadata_file, sep='\t', header=0)
    except Exception as e:
        raise Exception(f"Error loading metadata from {metadata_file}: {e}")

    return data_df, metadata_df


def remove_vivarium(metadata_df) -> pd.DataFrame:
    """
    Replaces 'Vivarium Control' with 'Ground Control' in the 'Factor Value[Spaceflight]' column of the given DataFrame.

    Args:
      metadata_df (pd.DataFrame): The input DataFrame containing metadata with a column 'Factor Value[Spaceflight]'.

    Returns:
      pd.DataFrame: The modified DataFrame with 'Vivarium Control' replaced by 'Ground Control' in the 'Factor Value[Spaceflight]' column.
    """
    metadata_df['Factor Value[Spaceflight]'] = metadata_df['Factor Value[Spaceflight]'].replace(
        {'Vivarium Control': 'Ground Control'})
    return metadata_df


def drop_lowcount(df, threshold=10):
    """
    Drops low-count genes from the DataFrame based on a specified threshold.

    Parameters:
    df (pandas.DataFrame): The input DataFrame containing gene counts.
    threshold (int): The minimum sum of counts required to keep a gene. Default is 10.

    Returns:
    pandas.DataFrame: The filtered DataFrame with low-count genes removed.

    Raises:
    Exception: If the DataFrame does not contain the expected 'transcript' or 'Unnamed: 0' column.
    """
    initial_length = len(df)

    if 'transcript' in df.columns:
        df_filtered = df[df.drop(columns=['transcript']).sum(axis=1) >= threshold]
    elif 'Unnamed: 0' in df.columns:
        df_filtered = df[df.drop(columns=['Unnamed: 0']).sum(axis=1) >= threshold]
    else:
        raise Exception("Check file format. Expected 'transcript' or 'Unnamed: 0' column.")

    final_length = len(df_filtered)
    print(f"Dropped {initial_length - final_length} low-count genes.")

    return df_filtered


def filtering(data_df, MRMR_filter=False, remove_non_protein=False, gene_counts_threshold=None) -> pd.DataFrame:
    """
    Apply one of the three filtering techniques - MRMR, non protein, gene counts
    """
    if MRMR_filter:
        new_df = data_df.copy()
        new_df = new_df.T
        # remove the first row of new_df
        new_df = new_df.iloc[1:]
        # remove the first column of new_df
        new_df = new_df.iloc[:, 1:]
        # convert the column names of new_df to strings
        new_df.columns = new_df.columns.astype(str)

        if not new_df.map(np.isreal).all().all():
            raise ValueError("Data contains non-numeric values.")
        if new_df.isnull().values.any():
            raise ValueError("Data contains missing values.")

        import pymrmr
        selected_features = pymrmr.mRMR(new_df, "MIQ", 250)
        print("Selected features:", selected_features)

        # convert list of selected features to integers
        selected_features = [int(feature) for feature in selected_features]
        # selected_features = [
        #     38636, 50360, 32715, 10813, 24976, 51942, 17387, 55307, 19177, 31021, 37988, 22076, 49610, 21270, 40434, 45081, 33107,
        #     28451, 48144, 9437, 120, 49863, 43049, 40784, 42449, 40039, 26718, 40765, 11350, 3743, 25403, 51285, 17579, 32766,
        #     50511, 52744, 17992, 17733, 48019, 31875, 50843, 49765, 54687, 42884, 42796, 27698, 15254, 28052, 15881, 38273,
        #     38137, 15584, 44930, 13618, 49220, 37927, 53674, 33434, 47969, 48310]
        # filter the data_df to only contain rows whose indices are in the selected_features list
        data_df = data_df.loc[selected_features]
        return data_df
    if remove_non_protein:
        server = Server(host='http://www.ensembl.org')
        dataset = (server.marts['ENSEMBL_MART_ENSEMBL'].datasets['mmusculus_gene_ensembl'])
        gene_info = dataset.query(attributes=['ensembl_gene_id', 'external_gene_name', 'gene_biotype'])
        filter_genes = gene_info[gene_info['Gene type'] == 'protein_coding']['Gene stable ID']
        data_df = data_df[data_df['Unnamed: 0'].isin(filter_genes)]
    if gene_counts_threshold:
        data_df = drop_lowcount(data_df, threshold=gene_counts_threshold)

    return data_df


@typechecked()
def normalize_data(X: pd.DataFrame, y: np.array, variation_threshold: Optional[float] = None,
                   coefficient_of_variation_threshold: Optional[float] = None) -> (
        pd.DataFrame, pd.Series, StandardScaler):
    """
    Function to normalize the data.
    """

    std_devs = np.std(X, axis=1)
    means = np.mean(X, axis=1)

    if variation_threshold is not None:
        high_variation_mask = std_devs >= variation_threshold
        X = X[high_variation_mask]
        y = y[high_variation_mask]
        std_devs = std_devs[high_variation_mask]
        means = means[high_variation_mask]

    if coefficient_of_variation_threshold is not None:
        nonzero_means = means != 0
        cv = np.zeros_like(std_devs)
        cv[nonzero_means] = std_devs[nonzero_means] / means[nonzero_means]
        high_cv_mask = cv >= coefficient_of_variation_threshold
        X = X[high_cv_mask]
        y = y[high_cv_mask]

    scaler = StandardScaler()
    X = pd.DataFrame(scaler.fit_transform(X), index=X.index, columns=X.columns)

    return X, y


def formatData(data_df, metadata_df, task: Literal["Spaceflight", "age"] = 'Spaceflight') -> (pd.DataFrame, np.array):
    """
    Format data into features (X) and target labels (y).

    Parameters:
    - data_df: DataFrame containing feature data.
    - metadata_df: DataFrame containing metadata, including target labels.

    Returns:
    - X: DataFrame containing feature variables.
    - y: Series or DataFrame containing target labels.
    """
    if task.lower() == 'spaceflight':
        labels_df = metadata_df[['Sample Name', 'Factor Value[Spaceflight]']]
        labels_df['Factor Value[Spaceflight]'] = labels_df['Factor Value[Spaceflight]'].apply(
            lambda x: 1 if x == "Space Flight" else 0)

        # drop "Unnamed: 0" column if it exists
        if 'Unnamed: 0' in data_df.columns:
            X = data_df.drop('Unnamed: 0', axis=1).values.T
        else:
            X = data_df.values.T
        y = []
        for sample_name in data_df.columns[1:]:
            label = labels_df.loc[labels_df['Sample Name'] == sample_name, 'Factor Value[Spaceflight]'].values[0]
            y.append(label)

        y = np.array(y)

    elif task.lower() == 'age':  # task is age
        labels_df = metadata_df[['Sample Name', 'Factor Value[Age]']]
        labels_df.loc[:, 'Factor Value[Age]'] = labels_df['Factor Value[Age]'].apply(lambda x: 1 if x == "32" else 0)

        # drop "Unnamed: 0" column if it exists
        if 'Unnamed: 0' in data_df.columns:
            X = data_df.drop('Unnamed: 0', axis=1).values.T
        else:
            X = data_df.values.T
        y = []
        for sample_name in data_df.columns[1:]:
            label = labels_df.loc[labels_df['Sample Name'] == sample_name, 'Factor Value[Age]'].values[0]
            y.append(label)

        y = np.array(y)
    else:
        raise ValueError("Invalid task. Choose 'Spaceflight' or 'Age'.")

    X = pd.DataFrame(X)
    assert type(X) == pd.DataFrame
    assert type(y) == np.ndarray

    return X, y


def get_feature_names(data_df, indices):
    """
    Given a list of feature indices, return the corresponding feature names.

    Parameters:
    - data_df: Original DataFrame containing the original feature names.
    - indices: List of indices for which to fetch the original feature names.

    Returns:
    - List of feature names corresponding to the given indices.
    """
    # Extract the feature names from the row index of data_df (before transpose)
    feature_names = data_df['Unnamed: 0'].tolist()

    # Map the indices to feature names
    return [feature_names[i] for i in indices]


def fold(model, X, y, KFold_partitions=4, stratified=True) -> (BaseEstimator, Dict[str, float]):
    """
    Partitions X, y to run (stratified) k-fold cross-validation using the given model.

    Parameters:
    - model: Machine learning model to be used for training.
    - X: Feature matrix.
    - y: Target vector.
    - KFold_partitions: Number of folds for cross-validation.
    - stratified: Whether to use stratified KFold. Default is True.

    Returns:
    - results: Dictionary with accuracy scores for each fold.
    - model: trained model
    """
    # Initialize KFold

    # Store evaluation results
    results = {'train_score_accuracy': [], 'test_score_accuracy': [], 'train_score_f1_macro': [],
               'test_score_f1_macro': []}

    # convert to dataframes
    X = pd.DataFrame(X)
    y = pd.DataFrame(y).squeeze()

    split = None
    if stratified:
        kf = StratifiedKFold(n_splits=KFold_partitions, shuffle=True, random_state=42)
        split = kf.split(X, y)
    else:
        kf = KFold(n_splits=KFold_partitions, shuffle=True, random_state=42)
        split = kf.split(X)

    # Split data and train model on each fold
    fold = 1
    for train_index, test_index in split:
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]

        # Train the model on the training data
        model.fit(X_train, y_train)

        # Evaluate on training data
        train_pred = model.predict(X_train)
        train_score_accuracy = accuracy_score(y_train, train_pred)  # Adjust metric as needed
        train_score_f1_macro = f1_score(y_train, train_pred, average='macro')  # Adjust metric as needed
        results['train_score_accuracy'].append(train_score_accuracy)  #
        results['train_score_f1_macro'].append(train_score_f1_macro)

        # Evaluate on testing data
        test_pred = model.predict(X_test)
        test_score_accuracy = accuracy_score(y_test, test_pred)  # Adjust metric as needed
        test_score_f1_macro = f1_score(y_test, test_pred, average='macro')  # Adjust metric as needed
        results['test_score_accuracy'].append(test_score_accuracy)
        results['test_score_f1_macro'].append(test_score_f1_macro)

        # Print results for each fold
        print(
            f"Fold {fold} - train_score_accuracy: {train_score_accuracy:.4f}, test_score_accuracy: {test_score_accuracy:.4f}")
        print(
            f"Fold {fold} - train_score_f1_macro: {train_score_f1_macro:.4f}, test_score_f1_macro: {test_score_f1_macro:.4f}")
        fold += 1

    # Overall results
    print("Results:")
    for key, value in results.items():
        print(f"{key}: {np.mean(value):.4f}")

    return model, results


def preprocessing_pipeline(
        dataset_type: Literal['STAR', 'RSEM', 'Normalized'] = 'STAR',
        variation_threshold: Optional[float] = None,
        coefficient_of_variation_threshold: Optional[float] = None,
        MRMR_filter: Optional[bool] = False,
        remove_non_protein: Optional[bool] = False,
        gene_counts_threshold: Optional[float] = None,
        seed: int = 42,
        task='age'
) -> object:
    # select and load dataset
    data_df, metadata_df = select_dataset(dataset_type)

    # merge vivarium data points into ground control
    metadata_df = remove_vivarium(metadata_df)

    # apply filtering -- temporarily commented out
    data_df = filtering(
        data_df, MRMR_filter=MRMR_filter,
        remove_non_protein=remove_non_protein,
        gene_counts_threshold=gene_counts_threshold
    )

    # format data into features (X) and labels (y)
    X, y = formatData(data_df, metadata_df, task=task)

    # normalize data (if given thresholds)
    if variation_threshold:
        X, y = normalize_data(X, y, variation_threshold=variation_threshold)
    if coefficient_of_variation_threshold:
        X, y = normalize_data(X, y, coefficient_of_variation_threshold=coefficient_of_variation_threshold)

    # return formatted X and y
    return X, y


def run_models(
        model: any,
        X: any,  # Can be a DataFrame, ndarray, or similar structure
        y: any,  # Can be a Series, ndarray, or similar structure
        do_kfold: bool = False,
        do_stratified_kfold: bool = True,
        kfold_partitions: int = 4
) -> Tuple[any, Optional[Dict[str, float]]]:
    """
    Runs model, kfold is a choice.
    """
    assert (do_kfold and do_stratified_kfold) == False, "Only one of kfold or stratified kfold can be True."

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    if not do_kfold and not do_stratified_kfold:
        model.fit(X_train, y_train)
        train_pred = model.predict(X_train)
        print("Train prediction accuracy:", accuracy_score(y_train, train_pred))
        test_pred = model.predict(X_test)
        print("Test prediction accuracy:", accuracy_score(y_test, test_pred))
        return model, None
    else:
        model, results = fold(model, X, y, KFold_partitions=kfold_partitions, stratified=do_stratified_kfold)
        return model, results


@typechecked
class DataAugmentation:
    @staticmethod
    def add_log_sqrt_and_scale(df: pd.DataFrame, y: np.array) -> (pd.DataFrame, pd.Series, StandardScaler):
        # noinspection PyUnresolvedReferences
        assert (
                       df < 0).any().any() == False, "Data contains negative values. Log and sqrt transformations require non-negative data."
        data = df.to_numpy()
        scaler1 = StandardScaler()

        # 1. Log transformation (log1p handles zeros gracefully)
        data_log = np.log1p(copy.deepcopy(data))

        # 2. Square root transformation
        data_sqrt = np.sqrt(copy.deepcopy(data))

        # Apply scaling
        df_scaled = pd.DataFrame(scaler1.fit_transform(data), index=df.index, columns=df.columns)

        # Apply scaling
        scaler = StandardScaler()
        df_log = pd.DataFrame(scaler.fit_transform(data_log), index=df.index, columns=df.columns)

        scaler = StandardScaler()
        df_sqrt = pd.DataFrame(scaler.fit_transform(data_sqrt), index=df.index, columns=df.columns)

        return pd.concat([df_scaled, df_log, df_sqrt], axis=0), np.concatenate([y, y, y]), scaler1

    @staticmethod
    def normalize_augmented(df_original: pd.DataFrame, dfs_augmented: List[pd.DataFrame], y: np.array) -> (
            pd.DataFrame, np.array, StandardScaler):
        """
        Normalize the augmented data.
        """
        scaler = StandardScaler()
        df_original = pd.DataFrame(scaler.fit_transform(df_original), index=df_original.index,
                                   columns=df_original.columns)

        for i, df in enumerate(dfs_augmented):
            dfs_augmented[i] = pd.DataFrame(scaler.transform(df), index=df.index, columns=df.columns)

        return pd.concat([df_original] + dfs_augmented, axis=0), np.tile(y, len(dfs_augmented) + 1), scaler

    # @staticmethod
    # def apply_augmentation_and_test(df: pd.DataFrame, y: np.array, func_augmentation: Callable, model_name: Literal['RF', "SVM", 'LG']):
    #   df_original = df.copy()
    #
    #
    #   X_train, X_test, y_train, y_test = train_test_split(
    #     df, y, test_size=0.2, random_state=42, stratify=y)


@typechecked
class Optimization:

    # noinspection PyShadowingNames
    @staticmethod
    def train_model_with_random_search(X: pd.DataFrame, y: np.array, model_name: Literal['RF', "SVM", 'LG'],
                                       low_variance_threshold: float = 0.0):
        n_iterations = 40
        k_folds = 4

        print(f"Model with VarianceThreshold {low_variance_threshold:.2f}")
        # Define SVM model

        if model_name == 'SVM':
            model = SVC()

            # Define the parameter distribution for RandomizedSearchCV
            param_dist = {
                'C': uniform(0.1, 100),  # Sample C values from a uniform distribution
                'kernel': ['linear', 'rbf'],  # Kernel type
                'gamma': ['scale', 'auto']  # Kernel coefficient for 'rbf'
            }
        elif model_name == 'LG':
            # Define Logistic Regression model
            model = LogisticRegression(max_iter=1000)

            # Define the parameter distribution for RandomizedSearchCV
            param_dist = {
                'C': [uniform(0.1, 100)],  # Regularization strength sampled from a uniform distribution
                'penalty': ['l2'],  # Penalty (l1 for Lasso, l2 for Ridge)
            }
        elif model_name == 'RF':
            # Initialize Random Forest model
            model = RandomForestClassifier(random_state=42, n_jobs=-1)

            # Define an improved parameter distribution
            param_dist = {
                'n_estimators': [randint(100, 1000)],  # Number of trees in the forest
                'max_depth': [randint(10, 100)],  # Maximum depth of the tree
                'min_samples_split': [randint(2, 11)],  # Minimum number of samples required to split an internal node
                'min_samples_leaf': [randint(1, 11)],  # Minimum number of samples required to be at a leaf node
                'max_features': ['auto', 'sqrt', 'log2'],
                # Number of features to consider when looking for the best split
                'bootstrap': [True, False],  # Whether bootstrap samples are used when building trees
                'criterion': ['gini', 'entropy'],  # Function to measure the quality of a split
                'class_weight': [None, 'balanced', 'balanced_subsample']  # Weights associated with classes
            }
        else:
            raise NotImplementedError('Model you specified is not implemented')

        # Create custom scorers for both accuracy and F1 (macro)
        scoring = {
            'accuracy': make_scorer(accuracy_score),
            'f1_macro': make_scorer(f1_score, average='macro')
        }

        # Wrap the model inside RandomizedSearchCV
        cross_validation = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=42)
        random_search = RandomizedSearchCV(model, param_distributions=param_dist,
                                           n_iter=n_iterations, cv=cross_validation, scoring=scoring, refit='f1_macro',
                                           random_state=42, n_jobs=-1)

        if low_variance_threshold != 0.0:
            # Remove low variance features
            col_count = X.shape[1]
            selector = VarianceThreshold(threshold=low_variance_threshold)  # You can adjust the threshold here
            X = selector.fit_transform(X)
            print(f"Removed {col_count - X.shape[1]} / {col_count} low variance columns")

        # Train the model using RandomizedSearchCV
        model = random_search.fit(X, y)

        # Best parameters based on F1-macro score (refit='f1_macro')
        print("Best parameters found: ", random_search.best_params_)

        # Best F1-macro score and accuracy from cross-validation
        print("Best macro-F1 score: ", random_search.cv_results_['mean_test_f1_macro'][random_search.best_index_])
        print("Best accuracy score: ", random_search.cv_results_['mean_test_accuracy'][random_search.best_index_])
        print("Data information:")
        print(pd.Series(y).value_counts())
        print("----")

        return random_search.best_params_, random_search.cv_results_['mean_test_f1_macro'][random_search.best_index_], \
            random_search.cv_results_['mean_test_accuracy'][random_search.best_index_], model

class FeatureImportance:
    @staticmethod
    def permutation_feature_importance(model_, X_, y_, genes=None, scoring='accuracy', n=20):
        # use sklearn permutation_importance on entire dataset
        r = permutation_importance(model_, X_, y_, n_repeats=5, scoring=scoring, random_state=23)
        # identify up to top n most important features
        means = list()
        stds = list()
        mins = list()
        maxes = list()
        gene_list = list()
        for i in r.importances_mean.argsort()[::-1][:n]:
            if r.importances_mean[i] - 2 * r.importances_std[i] > 0:
                # print(X.columns[i], round(r.importances_mean[i], 2), round(r.importances_std[i], 2))
                gene_list.append(genes[i])
                means.append(round(r.importances_mean[i], 2))
                stds.append(round(r.importances_std[i], 2))
                mins.append(r.importances[i].min())
                maxes.append(r.importances[i].max())

        feat_imp_df = pd.DataFrame({
            'feature': gene_list,
            'importance_mean': means,
            'importance_std': stds
        })

        print(r.importances_mean.argsort()[::-1][:n])
        return list(feat_imp_df.sort_values(by=['importance_mean'], ascending=False)['feature']), r

if __name__ == "__main__":
    # perform pre-processing to get X and y
    X, y = preprocessing_pipeline(dataset_type="RSEM", task='Spaceflight', remove_non_protein=True,
                                  gene_counts_threshold=20)

    # define model
    model = RandomForestClassifier()

    # run the model and display outputs
    run_models(model, X, y, do_stratified_kfold=True, kfold_partitions=3)
