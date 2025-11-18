import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

#Abertura da base de dados
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name='target')

#Divisão dos dados
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

#Treinamento do modelo
mlp = MLPClassifier(hidden_layer_sizes=(20,20,), max_iter=1000)
mlp.fit(X_train, y_train)

#Teste do aprendizado
y_pred = mlp.predict(X_train)
accuracy = accuracy_score(y_train, y_pred)
print(f"Acurácia: {accuracy:.4f}")