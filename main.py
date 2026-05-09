import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Passo 0: Importar a base de dados
dfML = pd.read_csv("database/clientes.csv", encoding="latin-1")
dfML = dfML.drop(columns=["id_cliente"])

dfNewClients = pd.read_csv("database/novos_clientes.csv", encoding="latin-1")

# Passo 1: Preparar a base de dados (Transformar textos em números)
encodProfissao = LabelEncoder()
dfML["profissao"] = encodProfissao.fit_transform(dfML["profissao"])
dfNewClients["profissao"] = encodProfissao.transform(dfNewClients["profissao"])

encodComportamentoPagamento = LabelEncoder()
dfML["comportamento_pagamento"] = encodComportamentoPagamento.fit_transform(dfML["comportamento_pagamento"])
dfNewClients["comportamento_pagamento"] = encodComportamentoPagamento.transform(dfNewClients["comportamento_pagamento"])

encodMixCredito = LabelEncoder()
dfML["mix_credito"] = encodMixCredito.fit_transform(dfML["mix_credito"])
dfNewClients["mix_credito"] = encodMixCredito.transform(dfNewClients["mix_credito"])

# Passo 2: Dividir a base em treino e teste
x = dfML.drop(columns=["score_credito"])
y = dfML["score_credito"]
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

# Passo 3: Treinar os modelos de Machine Learning
mRandomForest = RandomForestClassifier()
mKNN = KNeighborsClassifier()
mRandomForest.fit(x_train, y_train)
mKNN.fit(x_train, y_train)

# Passo 4: Avaliar a performance dos modelos
rfTestpredict = mRandomForest.predict(x_test)
knnTestpredict = mKNN.predict(x_test)

print("Random Forest:", accuracy_score(y_test, rfTestpredict))
print("KNN:", accuracy_score(y_test, knnTestpredict))

# Passo 5: Fazer previsões para novos clientes
fPredict = mRandomForest.predict(dfNewClients)
print(fPredict)