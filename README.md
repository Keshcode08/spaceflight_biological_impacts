# Predicting Biological Impacts of Spaceflight Using Mice Gene Expression Data

Our project uses machine learning to analyze NASA’s publicly available gene-expression dataset OSD-511 (https://osdr.nasa.gov/bio/repo/data/studies/OSD-511), which profiles mice flown on the International Space Station compared to ground control mice. Our goal is to build models that classify whether a sample came from a spaceflight or ground condition based on its signatures, and identify which genes are most important in driving the model’s predictions. Understanding these molecular changes is crucial for key stakeholders, such as NASA researchers, astronauts, and biomedical scientists, because these signatures inform risks to human health during long-duration missions. ML is an ideal approach for this problem because gene-expression datasets are extremely high-dimensional, nonlinear, and noisy; traditional statistical methods struggle to detect subtle patterns across thousands of genes, whereas ML models can efficiently learn predictive structure and highlight biologically meaningful markers.

NASA Mice Data: https://osdr.nasa.gov/bio/repo/data/studies/OSD-511/4

Group Members
- Sofia Lendahl
- Keshwanth Puligulla
- Viti Eachambadi

## Set-Up

We downloaded the dataset as a csv here and saved to the `data` folder: https://osdr.nasa.gov/geode-py/ws/studies/OSD-511/download?source=datamanager&file=GLDS-511_rna_seq_Normalized_Counts.csv

Metadata: 
The Sample Table metadata can be found in the ".txt" file starting with "s_". This file is located within the metadata zip file, OSD-511_metadata_OSD-511-ISA.zip, which can be downloaded from the site or from the "Files" panel under the "Study Metadata Files" category. We saved the `s_OSD-511.txt` to the `data` folder.

**EDA**
- Run the EDA.ipynb notebook with Python version 3.13
- Includes data filtering, transformations, and PCA analysis
- This notebook saves the formatted `raw_dataset.csv` to the `data` folder

**ML**
- Run the ML.ipynb notebook with Python version 3.13
- Involves stratified train-test split and filtering/transformations on those splits to prevent data leakage
- We evaluated Logistic Regression, Random Forest, and Neural Network using a StratifiedKFold and found optimal parameters using Grid Search for ROC AUC
- Obtained the top 20 most predictive genes from each model and saved their annotations to the `genes` folder

`filters.py` is imported into the notebooks and contains filtering functions.