# Classificação de Score de Crédito

Este projeto usa Machine Learning para prever o score de crédito de clientes. O objetivo é classificar novos perfis (Poor, Standard ou Good) com base no histórico financeiro e comportamento de pagamento.

## Como o projeto funciona
A ideia principal foi criar um modelo de classificação capaz de automatizar a análise de crédito. 

No arquivo `main.py`, você encontra todo o fluxo em um único script, ideal para uma visão rápida do processo. Já na pasta `ia_classificacao`, o código está dividido em etapas: uma para o treino e avaliação do modelo e outra focada apenas em rodar as previsões para novos dados.

## O que foi utilizado
*   **Python 3**
*   **Pandas**: Para carregar e organizar as bases de dados.
*   **Scikit-learn**: Para o processamento dos dados (LabelEncoder) e os modelos de classificação (Random Forest e KNN).

## Estrutura de arquivos
*   `database/`: Bases de dados em CSV.
*   `ia_classificacao/`: Scripts separados para treino e previsão.
*   `main.py`: Versão completa do código em um só arquivo.
*   `requirements.txt`: Lista das bibliotecas necessárias.

## Como rodar
1. Instale as bibliotecas:
   ```bash
   pip install -r requirements.txt
   ```
2. Para treinar o modelo e ver os resultados de acurácia:
   ```bash
   python ia_classificacao/treinar_modelo.py
   ```
3. Para classificar os novos clientes:
   ```bash
   python ia_classificacao/prever_clientes.py
   ```

## Resultado
Nos testes realizados, o algoritmo **Random Forest** entregou a melhor acurácia e foi o escolhido para gerar as previsões finais da base de novos clientes.
