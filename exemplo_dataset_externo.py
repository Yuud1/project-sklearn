import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import urllib.request
import zipfile
import os

def carregar_dataset_uci_exemplo():
    print("Exemplo: Carregando dataset do UCI")
    
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00292/Wholesale%20customers%20data.zip"
    
    try:
        print("Baixando dataset...")
        urllib.request.urlretrieve(url, "dataset.zip")
        
        with zipfile.ZipFile("dataset.zip", 'r') as zip_ref:
            zip_ref.extractall(".")
        
        df = pd.read_csv("Wholesale customers data.csv")
        if 'Channel' in df.columns:
            df = df.drop('Channel', axis=1)
        if 'Region' in df.columns:
            df = df.drop('Region', axis=1)
        
        X = df.values
        feature_names = df.columns.tolist()
        
        os.remove("dataset.zip")
        
        print(f"Dataset carregado: {X.shape[0]} amostras, {X.shape[1]} características")
        return X, feature_names
        
    except Exception as e:
        print(f"Erro ao carregar dataset do UCI: {e}")
        print("Usando dataset local ou do sklearn como fallback...")
        return None, None

def carregar_dataset_kaggle_exemplo(caminho_arquivo):
    print(f"Carregando dataset do Kaggle: {caminho_arquivo}")
    
    try:
        df = pd.read_csv(caminho_arquivo)
        
        colunas_remover = []
        for col in df.columns:
            if df[col].dtype == 'object':
                colunas_remover.append(col)
            elif df[col].nunique() == len(df):
                colunas_remover.append(col)
        
        df = df.drop(colunas_remover, axis=1)
        
        df = df.dropna()
        
        X = df.values
        feature_names = df.columns.tolist()
        
        print(f"Dataset carregado: {X.shape[0]} amostras, {X.shape[1]} características")
        return X, feature_names
        
    except Exception as e:
        print(f"Erro ao carregar dataset: {e}")
        return None, None

def carregar_dataset_csv_local(caminho_arquivo):
    print(f"Carregando dataset local: {caminho_arquivo}")
    
    try:
        df = pd.read_csv(caminho_arquivo)
        
        df_numerico = df.select_dtypes(include=[np.number])
        
        df_numerico = df_numerico.dropna()
        
        X = df_numerico.values
        feature_names = df_numerico.columns.tolist()
        
        print(f"Dataset carregado: {X.shape[0]} amostras, {X.shape[1]} características")
        return X, feature_names
        
    except Exception as e:
        print(f"Erro ao carregar dataset: {e}")
        return None, None

if __name__ == "__main__":
    print("="*60)
    print("EXEMPLOS DE CARREGAMENTO DE DATASETS EXTERNOS")
    print("="*60)

    print("\nPara usar com o kmeans_clustering.py:")
    print("1. Modifique a função carregar_dataset() no arquivo principal")
    print("2. Use uma das funções acima para carregar seus dados")
    print("3. Retorne X e feature_names no mesmo formato")

