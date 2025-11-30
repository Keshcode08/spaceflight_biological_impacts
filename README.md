# Final Project
https://osdr.nasa.gov/bio/repo/data/studies/OSD-511/4

Download the dataset as csv here: https://osdr.nasa.gov/geode-py/ws/studies/OSD-511/download?source=datamanager&file=GLDS-511_rna_seq_Normalized_Counts.csv

Metadata: 
OSD-511_metadata_OSD-511-ISA.zip, which can be downloaded here or from the "Files" panel under the "Study Metadata Files" category. s_OSD-511.txt





## 1. TL;DR

This repository contains the pipeline and tools to analyze genetic data from NASA's GLDS-511 dataset, which explores the effects of spaceflight on mice. The project employs feature selection, dimensionality reduction, and predictive modeling techniques to determine mice’s age and condition based on gene expression data.

### Quick Start:

- All required packages are listed in `environment.yml`. Install them by running:

  ```bash
  conda env create -f environment.yml
  ```

  *This will create a Conda environment with the default name specified in the **********************`environment.yml`********************** file. If you want to specify a custom name, use the **********************`-n`********************** flag, as shown below:*

  ```bash
  conda env create -f environment.yml -n your_env_name
  ```

- Activate the environment:

  ```bash
  conda activate your_env_name
  ```

  *Replace **********************`your_env_name`********************** with the name you provided when creating the environment, or use the default name specified in the **********************`environment.yml`********************** file.*

## 2. Why Conda?

We recommend using Conda for managing dependencies and environments due to:

- **Consistency:** Conda ensures package versions and dependencies are resolved correctly.
- **Ease of Use:** Seamless installation of data science packages and support for both pip and Conda.
- **Portability:** Share the `environment.yml` file to replicate the environment on any system.

## 3. Dataset Overview

This project analyzes three datasets from NASA’s Open Science Data Repository (OSD-511):

- `GLDS-511_rna_seq_STAR_Unnormalized_Counts.csv`
- `GLDS-511_rna_seq_RSEM_Unnormalized_Counts.csv`
- `GLDS-511_rna_seq_Normalized_Counts.csv`

These datasets include high-dimensional gene expression data from mice exposed to spaceflight conditions and control samples.

## 4. Setting Up Your Environment

### Using Conda

1. **Install Miniconda:**
   Download Miniconda from the [official website](https://docs.conda.io/en/latest/miniconda.html) and follow installation instructions.

2. **Clone the Repository:**

   ```bash
   git clone https://github.com/your-repo/nasa-mice-analysis.git
   cd nasa-mice-analysis
   ```

3. **Create the Environment:**

   ```bash
   conda env create -f environment.yml
   ```

   *This will install all dependencies specified in the **********************`environment.yml`********************** file and create an environment with the default name specified in the file.*

   *To use a custom name for your environment, run:*

   ```bash
   conda env create -f environment.yml -n your_env_name
   ```

4. **Activate the Environment:**

   ```bash
   conda activate your_env_name
   ```

   *Replace **********************`your_env_name`********************** with the name you provided when creating the environment, or use the default name if you did not specify one.*

5. **Deactivate the Environment When Done:**

   ```bash
   conda deactivate
   ```

For more guidance, see [Miniconda Tutorials](https://www.youtube.com/results?search_query=miniconda+tutorial).

## 5. Pipeline Guide

### `preprocessing_pipeline`

One of the main functions in `pipeline.py` is `preprocessing_pipeline`, which handles preprocessing steps such as filtering. Here’s how to use it:

1. **Import the Function:**
   Ensure the script is in your working directory or set the correct path.

   ```python
   from pipeline import preprocessing_pipeline
   ```

2. **Function Arguments:**

   - `dataset_type` (str): name of dataset ("STAR", "RSEM", etc.)
   - `task` (str): Task being completed.
   - Other parameters control filtering methods.

3. **Example Usage:**

   ```python
   preprocessing_pipeline(dataset_type="RSEM", 
                          task='Spaceflight', 
                          remove_non_protein=True, 
                          gene_counts_threshold=20)
   ```

4. **Output:**
   The function outputs `X, y` ready for model training.

## 6. Next Steps

- Run the preprocessing pipeline on the datasets to create a clean and reduced dataset.
- Train predictive models to classify mice’s age and condition.
- Experiment with your chosen techniques.

## 7. Additional Resources

- [NASA Open Science Data Repository](https://osdr.nasa.gov)
- [Conda Documentation](https://docs.conda.io/en/latest/)

## 8. Credits
- Sofia Lendahl
- Jay Yeung
- Tyler Zhao
- Willy Guan
- Arnav Mishra
- Kathryn Sun
- Ayush Raj
- Amber Fry
- Abby Lee