import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.decomposition import PCA
import os
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10

def criar_pasta_saida():
    pasta_saida = "output"
    if not os.path.exists(pasta_saida):
        os.makedirs(pasta_saida)
    return pasta_saida

def carregar_dados():
    arquivo_csv = "archive/Wholesale customers data.csv"
    
    df = pd.read_csv(arquivo_csv)
    if 'Channel' in df.columns:
        df = df.drop(['Channel', 'Region'], axis=1)
    
    X = df.values
    feature_names = df.columns.tolist()
    
    print(f"Dataset carregado: {X.shape[0]} amostras, {X.shape[1]} variáveis")
    return X, feature_names

def preprocessar(X):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler

def avaliar_k(X, k_min=2, k_max=10):
    resultados = {}
    modelos = {}
    
    for k in range(k_min, k_max + 1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=15, max_iter=300)
        labels = kmeans.fit_predict(X)
        silhueta = silhouette_score(X, labels)
        resultados[k] = silhueta
        modelos[k] = kmeans
        print(f"k={k}: silhueta={silhueta:.4f}")
    
    return resultados, modelos

def plot_silhueta_curva(resultados, melhor_k, pasta_saida):
    fig, ax = plt.subplots(figsize=(10, 6))
    
    k_vals = list(resultados.keys())
    sil_vals = list(resultados.values())
    
    ax.plot(k_vals, sil_vals, 'o-', linewidth=2.5, markersize=9, 
            color='#2E86AB', markerfacecolor='#A23B72', markeredgewidth=2)
    ax.axvline(x=melhor_k, color='#F18F01', linestyle='--', 
               linewidth=2.5, alpha=0.8, label=f'k ótimo = {melhor_k}')
    
    for k, s in zip(k_vals, sil_vals):
        ax.text(k, s + 0.01, f'{s:.3f}', ha='center', va='bottom', 
                fontsize=9, fontweight='bold')
    
    ax.set_xlabel('Número de Clusters (k)', fontweight='bold')
    ax.set_ylabel('Coeficiente de Silhueta', fontweight='bold')
    ax.set_title('Análise de Silhueta: Seleção do Número Ótimo de Clusters', 
                 fontweight='bold', pad=15)
    ax.set_xticks(k_vals)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(loc='best', framealpha=0.9)
    
    plt.tight_layout()
    caminho = os.path.join(pasta_saida, 'silhueta_vs_k.png')
    plt.savefig(caminho, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    return caminho

def plot_clusters(X, modelo, k, feature_names, pasta_saida):
    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X)
    centros_2d = pca.transform(modelo.cluster_centers_)
    
    labels = modelo.labels_
    var_explicada = pca.explained_variance_ratio_.sum()
    
    fig, ax = plt.subplots(figsize=(11, 8))
    
    cores = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E', 
             '#BC4749', '#6C757D', '#FFB627'][:k]
    
    for i in range(k):
        mask = labels == i
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1], c=cores[i], 
                  label=f'Grupo {i+1}', s=60, alpha=0.65, 
                  edgecolors='black', linewidth=0.8, zorder=2)
    
    ax.scatter(centros_2d[:, 0], centros_2d[:, 1], c='#1A1A1A', 
              marker='X', s=400, linewidths=3, label='Centróides', 
              zorder=10, edgecolors='white')
    
    ax.set_xlabel(f'Primeira Componente Principal ({pca.explained_variance_ratio_[0]:.1%} variância)', 
                  fontweight='bold')
    ax.set_ylabel(f'Segunda Componente Principal ({pca.explained_variance_ratio_[1]:.1%} variância)', 
                  fontweight='bold')
    ax.set_title(f'Segmentação de Clientes: {k} Grupos Identificados', 
                 fontweight='bold', pad=15)
    ax.legend(loc='best', framealpha=0.9, ncol=2)
    ax.grid(True, alpha=0.25, linestyle='--')
    
    plt.tight_layout()
    caminho = os.path.join(pasta_saida, 'clusters_visualizacao.png')
    plt.savefig(caminho, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    return caminho

def plot_silhueta_detalhada(X, modelo, k, pasta_saida):
    labels = modelo.predict(X)
    silhuetas = silhouette_samples(X, labels)
    silhueta_media = silhouette_score(X, labels)
    
    fig, ax = plt.subplots(figsize=(11, 8))
    
    y_lower = 10
    cores = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E', 
             '#BC4749', '#6C757D', '#FFB627'][:k]
    
    for i in range(k):
        silhueta_cluster = silhuetas[labels == i]
        silhueta_cluster.sort()
        
        tamanho = silhueta_cluster.shape[0]
        y_upper = y_lower + tamanho
        
        ax.fill_betweenx(np.arange(y_lower, y_upper), 0, silhueta_cluster,
                        facecolor=cores[i], edgecolor=cores[i], alpha=0.7)
        ax.text(-0.05, y_lower + 0.5 * tamanho, f'G{i+1}', 
               verticalalignment='center', fontweight='bold')
        
        y_lower = y_upper + 10
    
    ax.axvline(x=silhueta_media, color='#C73E1D', linestyle='--', 
              linewidth=2.5, label=f'Média: {silhueta_media:.3f}')
    
    ax.set_xlabel('Coeficiente de Silhueta', fontweight='bold')
    ax.set_ylabel('Índice da Amostra', fontweight='bold')
    ax.set_title(f'Distribuição de Silhueta por Grupo (k={k})', 
                fontweight='bold', pad=15)
    ax.set_ylim([0, len(X) + (k + 1) * 10])
    ax.legend(loc='upper right', framealpha=0.9)
    ax.grid(True, alpha=0.25, linestyle='--', axis='x')
    
    plt.tight_layout()
    caminho = os.path.join(pasta_saida, 'silhueta_detalhada.png')
    plt.savefig(caminho, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    return caminho

def gerar_relatorio(resultados, melhor_k, melhor_silhueta, X, modelo, feature_names, pasta_saida):
    relatorio = f"""
{'='*70}
RELATÓRIO TÉCNICO: ANÁLISE DE CLUSTERING K-MEANS
{'='*70}

1. METODOLOGIA
--------------
Algoritmo: K-Means Clustering
Métrica de Avaliação: Coeficiente de Silhueta
Range de k testado: {min(resultados.keys())} a {max(resultados.keys())}
Inicializações: 15
Iterações máximas: 300

2. DATASET
----------
Amostras: {X.shape[0]}
Variáveis: {X.shape[1]}
Características: {', '.join(feature_names)}

3. RESULTADOS DA AVALIAÇÃO
---------------------------
"""
    
    for k in sorted(resultados.keys()):
        sil = resultados[k]
        marcador = " ÓTIMO" if k == melhor_k else ""
        relatorio += f"   k = {k:2d}  |  Silhueta: {sil:.4f}{marcador}\n"
    
    relatorio += f"""
4. CONCLUSÃO
------------
Número ótimo de clusters: k = {melhor_k}
Coeficiente de silhueta: {melhor_silhueta:.4f}

Interpretação:
"""
    
    if melhor_silhueta > 0.5:
        interp = "Excelente separação entre clusters. Estrutura bem definida."
    elif melhor_silhueta > 0.3:
        interp = "Boa separação entre clusters. Estrutura razoavelmente definida."
    elif melhor_silhueta > 0.2:
        interp = "Separação moderada. Alguma sobreposição entre clusters."
    else:
        interp = "Separação fraca. Clusters podem não ser bem distintos."
    
    relatorio += f"{interp}\n\n"
    
    relatorio += f"""5. MÉTRICAS ADICIONAIS
-------------------
Inertia (SSE): {modelo.inertia_:.2f}
Tamanho dos grupos:
"""
    
    labels = modelo.labels_
    for i in range(melhor_k):
        tamanho = np.sum(labels == i)
        percentual = (tamanho / len(labels)) * 100
        relatorio += f"   Grupo {i+1}: {tamanho} amostras ({percentual:.1f}%)\n"
    
    relatorio += f"""
{'='*70}
Relatório gerado automaticamente.
{'='*70}
"""
    
    caminho = os.path.join(pasta_saida, 'relatorio.txt')
    with open(caminho, 'w', encoding='utf-8') as f:
        f.write(relatorio)
    
    print(relatorio)
    return caminho

def main():
    pasta_saida = criar_pasta_saida()
    
    X, feature_names = carregar_dados()
    X_scaled, scaler = preprocessar(X)
    
    print("\nAvaliando diferentes valores de k...")
    resultados, modelos = avaliar_k(X_scaled, k_min=2, k_max=10)
    
    melhor_k = max(resultados, key=resultados.get)
    melhor_silhueta = resultados[melhor_k]
    modelo_final = modelos[melhor_k]
    
    print(f"\nMelhor k: {melhor_k} (silhueta: {melhor_silhueta:.4f})")
    
    print("\nGerando visualizações...")
    caminho1 = plot_silhueta_curva(resultados, melhor_k, pasta_saida)
    caminho2 = plot_clusters(X_scaled, modelo_final, melhor_k, feature_names, pasta_saida)
    caminho3 = plot_silhueta_detalhada(X_scaled, modelo_final, melhor_k, pasta_saida)
    
    print("\nGerando relatório...")
    caminho4 = gerar_relatorio(resultados, melhor_k, melhor_silhueta, X_scaled, 
                               modelo_final, feature_names, pasta_saida)
    
    print(f"\n✓ Análise concluída. Arquivos salvos em '{pasta_saida}/':")
    print(f"  - {os.path.basename(caminho1)}")
    print(f"  - {os.path.basename(caminho2)}")
    print(f"  - {os.path.basename(caminho3)}")
    print(f"  - {os.path.basename(caminho4)}")

if __name__ == "__main__":
    main()

