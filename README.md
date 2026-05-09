# Classificação de Score de Crédito com Machine Learning

Este projeto utiliza algoritmos de classificação para prever o score de crédito de clientes baseando-se em seu histórico e comportamento financeiro.

## 📋 Descrição do Projeto
O objetivo é automatizar o processo de análise de crédito, classificando novos clientes em categorias (Poor, Standard, Good) utilizando modelos de Machine Learning treinados com dados históricos.

## 🛠️ Tecnologias Utilizadas
*   **Python 3.x**
*   **Pandas**: Manipulação e análise de dados.
*   **Scikit-learn**: Implementação dos modelos de Machine Learning (`RandomForestClassifier`, `KNeighborsClassifier`) e pré-processamento (`LabelEncoder`).

## 📁 Estrutura do Projeto
*   `database/`: Contém os arquivos CSV com os dados dos clientes.
*   `ia_classificacao/`:
    *   `treinar_modelo.py`: Script para treinar os modelos e avaliar a acurácia.
    *   `prever_clientes.py`: Script que aplica o modelo treinado para classificar novos clientes.
*   `main.py`: Versão consolidada do processo de ML.

## 🚀 Como Executar
1. Instale as dependências:
   ```bash
   pip install pandas scikit-learn
   ```
2. Para treinar e ver a performance dos modelos:
   ```bash
   python ia_classificacao/treinar_modelo.py
   ```
3. Para prever o score de novos clientes:
   ```bash
   python ia_classificacao/prever_clientes.py
   ```

## 📊 Resultados
O modelo **Random Forest** apresentou a melhor performance durante os testes, sendo o escolhido para as previsões finais.
