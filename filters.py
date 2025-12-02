import pandas as pd
import numpy as np
from pybiomart import Server

def drop_lowcount(X, threshold=10):
    return X.loc[:,(X > 1).sum(axis=0) > threshold]

def filter_vars(X, quantile=0.5):
    gene_vars = X.var(axis=0)
    threshold = gene_vars.quantile(quantile)
    return X.loc[:, gene_vars >= threshold]

def remove_non_protein_genes(X):
    """Keep protein-coding genes only using BioMart."""
    server = Server(host='http://www.ensembl.org')
    dataset = server['ENSEMBL_MART_ENSEMBL']['mmusculus_gene_ensembl']
    gene_info = dataset.query(attributes=['ensembl_gene_id', 'external_gene_name', 'gene_biotype'])
    protein_genes = set(gene_info.loc[gene_info['Gene type'] == 'protein_coding', 'Gene stable ID'])
    return X.loc[:, X.columns.intersection(protein_genes)]