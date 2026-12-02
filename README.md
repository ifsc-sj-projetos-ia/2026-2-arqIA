
# Estimador de Aluguel no Brasil

## 1. Sobre o projeto

Aplicação Streamlit que oferece uma referência de aluguel por m² para cidades e bairros brasileiros. Um modelo Random Forest estima a mediana mensal agregada (`mediana_m2`), e a interface também mostra o último valor histórico anterior ao mês selecionado. O resultado não é uma avaliação individual do imóvel.

## 2. Funcionalidades

- Seleção de cidade, bairro dinâmico e mês de referência disponível.
- Entrada da área do imóvel.
- Estimativa por m² e cálculo ilustrativo do aluguel mensal.
- Comparação com o último valor histórico anterior para a cidade e o bairro.
- Valores monetários formatados em reais.

## 3. Tecnologias

| Ferramenta | Uso |
|---|---|
| Python, pandas e NumPy | Aplicação, leitura e preparação dos dados. |
| Streamlit | Interface web. |
| scikit-learn e joblib | Pipeline de regressão e carregamento do modelo salvo. |
| Jupyter, Matplotlib e Seaborn | Treinamento, avaliação e gráficos no notebook. |

## 4. Dados e preparação

Fonte: [Guru dos Imóveis](https://gurudosimoveis.com.br/dados), séries mensais agregadas por cidade, bairro e transação. A fonte informa licença **CC-BY 4.0** e preço mediano por m² em reais.

As 13 cidades são Belém, Belo Horizonte, Campo Grande, Cuiabá, Curitiba, Florianópolis, Fortaleza, Goiânia, João Pessoa, Porto Alegre, Recife, Salvador e São Paulo.

Dos **70.009 registros iniciais** nos CSVs (venda e aluguel), 21.921 eram de aluguel. A limpeza removeu 3.085 registros sem `mediana_m2`, 32 valores nulos ou negativos e 988 outliers IQR identificados por cidade. Não houve remoção por percentis incoerentes nem de duplicatas exatas. A base final tem **17.816 registros**; os valores ausentes não foram preenchidos artificialmente. O detalhamento por cidade e os limites IQR estão em `data/processed/relatorio_limpeza_alugueis.csv`.

## 5. Modelagem e resultados

O alvo é `mediana_m2`. Os preditores são `cidade`, `bairro`, `ano`, `mes_seno` e `mes_cosseno`; o mês é representado ciclicamente para preservar a proximidade entre dezembro e janeiro. `p25_m2` e `p75_m2` não são usados como preditores.

O notebook compara Regressão Linear, Random Forest Regressor e Gradient Boosting Regressor. A divisão temporal usa setembro de 2025 a agosto de 2026 para treino (13.809 registros) e setembro a dezembro de 2026 para teste (4.007 registros). A seleção entre os modelos usa MAE médio em quatro folds expansivos `TimeSeriesSplit`, cada um validado em dois meses. O Random Forest foi selecionado entre os três modelos de Machine Learning, com MAE médio de validação 5,1900 (desvio-padrão 0,8625).

Resultados dos quatro métodos no mesmo conjunto de teste:

| Método | MAE | RMSE | R² |
|---|---:|---:|---:|
| Mediana global do treino | 15,7147 | 20,6121 | -0,0829 |
| Mediana histórica por cidade e bairro | 7,7539 | 12,8907 | 0,5765 |
| Último valor conhecido por cidade e bairro | **5,3551** | **10,6455** | **0,7112** |
| Random Forest | 8,9616 | 13,5818 | 0,5298 |

Os baselines históricos usam somente o treino; combinações sem histórico recebem a mediana global do treino (`R$ 37,00/m²`). **O último valor conhecido superou o Random Forest neste teste.** O modelo permanece como componente de Machine Learning da aplicação, mas os resultados não demonstram superioridade sobre essa referência simples.

## 6. Instalação e execução

Requisitos: Git e Python 3.10 ou superior. No Linux:

```bash
git clone https://github.com/ifsc-sj-projetos-ia/2026-2-arqIA.git
cd 2026-2-arqIA

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt

jupyter notebook notebooks/treinamento_modelos.ipynb
```

Execute todas as células do notebook em ordem. A última célula gera ou substitui `models/estimador_aluguel.joblib`. O arquivo do modelo não é armazenado no GitHub; portanto, é necessário gerá-lo antes de iniciar a aplicação.

Depois do treinamento, execute:

```bash
streamlit run app.py
```

## 7. Limitações

- Os dados são medianas agregadas por bairro e mês; não descrevem imóveis individuais.
- A área não é preditora do modelo: serve apenas para multiplicar o valor por m² e ilustrar um total mensal. Quartos, banheiros, vagas, conservação e localização dentro do bairro também não são considerados.
- Bairros não encontrados durante o treinamento são tratados pelo encoder como categorias desconhecidas, sem aprendizado de um efeito específico para esses bairros. Portanto, as previsões nesses casos podem ser menos confiáveis.
- Dezembro de 2026 tem 444 registros, contra 1.184–1.191 nos três meses anteriores, e não contém São Paulo nem Porto Alegre. A cobertura incompleta altera a composição do teste e limita a interpretação das métricas.
- A avaliação cobre um único período de teste e não comprova desempenho futuro ou em todo o Brasil.

## 8. Licença

O código está sob a licença MIT, conforme [`LICENSE`](LICENSE). Os dados do Guru dos Imóveis são identificados pela fonte como CC-BY 4.0; ao reutilizá-los, mantenha a atribuição:

> Fonte: Guru dos Imóveis (gurudosimoveis.com.br), dados sob licença CC-BY 4.0.

Consulte a [página de dados do Guru dos Imóveis](https://gurudosimoveis.com.br/dados) e a [licença CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/).
