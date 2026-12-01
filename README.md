# ArqIA

Assistente de apoio à decisão para estudos preliminares de implantação de residências no terreno.

Projeto prático de IA (ICD / ADS), IFSC.

## 1. Problema e Motivação

Na fase inicial de um projeto arquitetônico, decisões como a orientação da casa no terreno afetam o conforto e o consumo de energia, mas costumam ser tomadas com pouca análise. O ArqIA ajuda o arquiteto a comparar opções de implantação **antes** de desenvolver o projeto.

O sistema apresenta:

1. **Orientação recomendada:** comparação da carga estimada de aquecimento e resfriamento para cada orientação.
2. **Sol e sombra:** exposição solar das fachadas ao longo do ano, considerando a sombra dos vizinhos.
3. **Ventilação:** vento predominante e sugestões de aberturas.
4. **Eficiência energética:** estimativa comparativa de desempenho.
5. **Recomendações:** pontos de atenção para o projeto.

### O que o ArqIA não faz

- Não desenvolve planta baixa.
- Não substitui o arquiteto.
- Não garante que uma implantação é a melhor possível. Os valores são **comparativos**, não consumo real.
- Não faz avaliação estrutural nem aprovação normativa.

## 2. Divisão entre IA e regras

| Parte | Técnica | Dados |
|---|---|---|
| Estimativa de carga de aquecimento e resfriamento | Machine Learning (regressão) | UCI Energy Efficiency |
| Importância das características | Machine Learning (SHAP) | UCI Energy Efficiency |
| Comparação de orientações ("e se?") | Usa o modelo treinado | Entrada do usuário |
| Sol e sombra | Física (`pvlib` + geometria do vizinho) | Latitude e INMET |
| Ventilação e entorno | Regras simples | Vento predominante do INMET |

Somente as duas primeiras linhas e o "e se?" usam o modelo de ML. O restante é física e regras, e está identificado como tal.

## 3. Dados

### 3.1 UCI Energy Efficiency (modelo de ML)

- **Fonte:** UCI Machine Learning Repository (Tsanas e Xifara, 2012).
- **Conteúdo:** 768 edificações simuladas.
- **Variáveis de entrada:** compacidade relativa, área de superfície, área de parede, área de telhado, altura total, orientação, área de vidro e distribuição da área de vidro.
- **Alvos:** carga de aquecimento e carga de resfriamento.
- **Tratamento:** inspeção, verificação de valores ausentes e duplicados, normalização quando necessária e divisão treino/teste.

### 3.2 INMET (clima local)

- **Fonte:** dados históricos das estações automáticas do INMET.
- **Estação:** Florianópolis (A806), ano de 2025.
- **Uso:** rosa dos ventos, radiação e temperaturas para o módulo de sol e ventilação.
- **Tratamento:** remoção do cabeçalho da estação, conversão de vírgula decimal e tratamento de valores ausentes (`-9999`).

## 4. Modelo e Resultados

- **Baseline:** regressão linear.
- **Modelos alternativos:** Random Forest e Gradient Boosting.
- **Métricas:** MAE, RMSE e R², com divisão treino/teste e validação cruzada.
- **Interpretação:** importância de variáveis com SHAP.

| Modelo | MAE | RMSE | R² |
|---|---|---|---|
| Regressão linear (baseline) | _a preencher_ | _a preencher_ | _a preencher_ |
| Random Forest | _a preencher_ | _a preencher_ | _a preencher_ |
| Gradient Boosting | _a preencher_ | _a preencher_ | _a preencher_ |

**Análise de erros:** _a preencher_

## 5. Instruções de Execução

### Opção A: Google Colab

Abra o notebook em `notebooks/` e execute as células em ordem. _(inserir link do Colab)_

### Opção B: local

```bash
git clone <URL-DO-REPOSITORIO>
cd arqia
python -m venv .venv
source .venv/bin/activate   # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Para rodar o app:

```bash
streamlit run app/app.py
```

### Dados

- A base UCI deve ficar em `data/raw/`.
- O CSV da estação A806 (INMET, 2025) deve ficar em `data/raw/`.

## 6. Estrutura do repositório

```
arqia/
├── app/             # app em Streamlit
├── data/
│   ├── raw/         # dados originais
│   └── processed/   # dados tratados
├── notebooks/       # análise e treino
├── src/             # funções de dados, modelo, sol/sombra e regras
├── docs/            # relatório curto (escopo e análise ética)
├── requirements.txt
├── LICENSE
└── README.md
```

## 7. Limitações e cuidados éticos

- O modelo de energia foi treinado com dados **simulados** e de **clima diferente do brasileiro**. Os resultados valem como comparação entre opções, não como previsão de consumo em Florianópolis.
- O clima vem de **uma única estação**, que pode não representar bem o terreno do usuário.
- Vegetação e vizinhança são tratadas por regras e geometria, não aprendidas por ML.
- Há risco de excesso de confiança na estimativa: o sistema serve para estudos preliminares e a decisão é do profissional.

## 8. Próximos passos

- Gerar dados simulados próprios para o clima local (por exemplo, com EnergyPlus ou Ladybug).
- Incluir vegetação e ventos nos dados de treino.

## 9. Licença

MIT. Veja o arquivo `LICENSE`.
