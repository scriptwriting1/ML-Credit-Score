import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# Passo 0: Importar a base de dados
dfML = pd.read_csv("database/clientes.csv", encoding="latin-1")
dfML = dfML.drop(columns=["id_cliente"])

dfNewClients = pd.read_csv("database/novos_clientes.csv", encoding="latin-1")

# Passo 1: Preparar a base de dados (Transformar textos em números)
# Nota: Treinamos o encoder na base principal para aplicar na nova base
encodProfissao = LabelEncoder()
dfML["profissao"] = encodProfissao.fit_transform(dfML["profissao"])
dfNewClients["profissao"] = encodProfissao.transform(dfNewClients["profissao"])

encodComportamentoPagamento = LabelEncoder()
dfML["comportamento_pagamento"] = encodComportamentoPagamento.fit_transform(dfML["comportamento_pagamento"])
dfNewClients["comportamento_pagamento"] = encodComportamentoPagamento.transform(dfNewClients["comportamento_pagamento"])

encodMixCredito = LabelEncoder()
dfML["mix_credito"] = encodMixCredito.fit_transform(dfML["mix_credito"])
dfNewClients["mix_credito"] = encodMixCredito.transform(dfNewClients["mix_credito"])

# Passo 3: Treinar o modelo de Machine Learning
x = dfML.drop(columns=["score_credito"])
y = dfML["score_credito"]

mRandomForest = RandomForestClassifier()
mRandomForest.fit(x, y)

# Passo 5: Fazer previsões para novos clientes
fPredict = mRandomForest.predict(dfNewClients)
print("Previsões para os novos clientes:")
print(fPredict)
