
# Estimador de Aluguel no Brasil
Haydée Murara e Isaac Kozuchovski

## 1. Sobre o projeto

Aplicação Streamlit que oferece uma referência de aluguel por m² para cidades e bairros brasileiros. Um Random Forest estima a mediana mensal agregada (`mediana_m2`) para o mês seguinte ao último mês completo disponível na base. O resultado não é uma avaliação individual do imóvel.

## 2. Funcionalidades

- Seleção de cidade e bairro, priorizando bairros com registro no último mês completo.
- Entrada da área do imóvel.
- Estimativa automática para o mês seguinte ao último mês completo, por m² e como cálculo ilustrativo do aluguel mensal.
- Comparação com o último valor histórico disponível para cidade e bairro.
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

Dos **70.009 registros iniciais** nos CSVs (venda e aluguel), 21.921 eram de aluguel. A limpeza removeu 3.085 registros sem `mediana_m2`, 32 registros com valores de `mediana_m2` iguais a zero ou negativos e 988 outliers IQR identificados por cidade. Não houve remoção por percentis incoerentes nem de duplicatas exatas. A base final tem **17.816 registros**; os valores ausentes não foram preenchidos artificialmente. O detalhamento por cidade e os limites IQR estão em `data/processed/relatorio_limpeza_alugueis.csv`.

Para reproduzir a preparação a partir dos CSVs brutos, execute na raiz do projeto:

```bash
python src/limpeza.py
```

O script ignora a linha inicial de metadados quando presente, aplica os filtros e o IQR por cidade e compara a reprodução com os arquivos processados existentes antes de gravar. Se encontrar divergência, interrompe sem sobrescrever o arquivo divergente.

## 5. Modelagem e resultados

O alvo é `mediana_m2`. Os preditores são `cidade`, `bairro`, `ano`, `mes_seno` e `mes_cosseno`; o mês é representado ciclicamente para preservar a proximidade entre dezembro e janeiro. `p25_m2` e `p75_m2` não são usados como preditores.

O notebook compara Regressão Linear, Random Forest Regressor e Gradient Boosting Regressor. A divisão temporal usa setembro de 2025 a agosto de 2026 para treino (13.809 registros) e setembro a dezembro de 2026 para teste (4.007 registros). A seleção entre os três modelos de Machine Learning usa MAE médio em quatro folds expansivos `TimeSeriesSplit`, cada um validado em dois meses. O Random Forest foi selecionado com MAE médio de validação 5,1900 (desvio-padrão 0,8625). O resultado do teste representa esse único corte temporal; não demonstra previsão operacional mensal com atualização do treinamento.

Resultados dos quatro métodos no mesmo conjunto de teste:

| Método | MAE | RMSE | R² |
|---|---:|---:|---:|
| Mediana global do treino | 15,7147 | 20,6121 | -0,0829 |
| Mediana histórica por cidade e bairro | 7,7562 | 12,8473 | 0,5793 |
| Último valor conhecido por cidade e bairro | **5,3574** | **10,5929** | **0,7140** |
| Random Forest | 8,9616 | 13,5818 | 0,5298 |

Os baselines históricos usam somente registros de treino anteriores ao mês previsto. Se não houver histórico para a combinação cidade+bairro, usam a mediana da cidade e, por último, a mediana global do treino. **O último valor conhecido superou o Random Forest neste teste.**

Resultados de sensibilidade no mesmo teste, excluindo dezembro (3.563 registros):

| Método | MAE | RMSE | R² |
|---|---:|---:|---:|
| Mediana global do treino | 15,3205 | 20,0438 | -0,0770 |
| Mediana histórica por cidade e bairro | 7,3486 | 12,2038 | 0,6007 |
| Último valor conhecido por cidade e bairro | **4,8483** | **9,7330** | **0,7460** |
| Random Forest | 8,5711 | 12,9750 | 0,5487 |

Excluir dezembro melhora as métricas dos métodos, mas não altera a conclusão de que a persistência superou o Random Forest neste recorte.

No teste, a avaliação por combinação cidade+bairro foi:

| Categoria | Linhas | Combinações cidade+bairro | MAE do Random Forest |
|---|---:|---:|---:|
| Conhecido | 3.806 | 1.245 | 8,4658 |
| Não visto | 201 | 93 | 18,3498 |

As categorias são determinadas pela presença do par cidade+bairro no treino e cobrem todas as 4.007 linhas de teste.

As métricas e tabelas acima pertencem exclusivamente à avaliação experimental do Random Forest ajustado até agosto de 2026. Depois dessa avaliação, o artefato do aplicativo é ajustado separadamente com os 17.372 registros de setembro de 2025 a novembro de 2026; dezembro fica fora do treinamento. O artefato final é avaliado separadamente nos 444 registros de dezembro. O cartão de MAE por cidade usa somente essa avaliação de dezembro e fica indisponível para cidades sem registros naquele mês. Os resultados do holdout experimental setembro–dezembro continuam associados apenas ao modelo experimental e não são atribuídos ao artefato final. A atualização da base de dados não retreina automaticamente o modelo; para incorporar novos meses ao treinamento, é necessário executar novamente a etapa correspondente do notebook.

## 6. Instalação e execução

Requisitos: Git e Python 3.12. No Linux:

```bash
git clone https://github.com/ifsc-sj-projetos-ia/2026-2-estima-aluguel.git
cd 2026-2-estima-aluguel

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt

python src/limpeza.py
jupyter notebook notebooks/treinamento_modelos.ipynb
```

Execute todas as células do notebook em ordem. A última célula gera ou substitui `models/estimador_aluguel.joblib`. O arquivo do modelo não é armazenado no GitHub; portanto, é necessário gerá-lo antes de iniciar a aplicação.

Depois de preparar os dados e gerar o modelo, execute:

```bash
streamlit run app.py
```

O aplicativo solicita cidade, bairro e área; não há seleção manual de mês. Ele identifica o último mês completo da base e estima automaticamente o mês seguinte. Bairros com dado no último mês completo aparecem primeiro; se um bairro só tiver histórico mais antigo, a interface informa a data da observação usada como referência.

## 7. Limitações

- Os dados são medianas agregadas por bairro e mês; não descrevem imóveis individuais.
- A área não é preditora do modelo: serve apenas para multiplicar o valor por m² e ilustrar um total mensal. Quartos, banheiros, vagas, conservação e localização dentro do bairro também não são considerados.
- Bairros não encontrados durante o treinamento são tratados pelo encoder como categorias desconhecidas, sem aprendizado de um efeito específico para esses bairros. Portanto, as previsões nesses casos podem ser menos confiáveis.
- Dezembro de 2026 tem 444 registros, contra 1.184–1.191 nos três meses anteriores, e não contém São Paulo nem Porto Alegre. A tabela de sensibilidade sem dezembro mostra como a composição incompleta afeta as métricas.
- A avaliação cobre um único período de teste e não demonstra previsão operacional de um mês à frente com atualização mensal do treinamento, nem comprova desempenho futuro ou em todo o Brasil.

## 8. Licença

O código está sob a licença MIT, conforme [`LICENSE`](LICENSE). Os dados do Guru dos Imóveis são identificados pela fonte como CC-BY 4.0; ao reutilizá-los, mantenha a atribuição:

> Fonte: Guru dos Imóveis (gurudosimoveis.com.br), dados sob licença CC-BY 4.0, filtrados e tratados neste projeto.

Consulte a [página de dados do Guru dos Imóveis](https://gurudosimoveis.com.br/dados) e a [licença CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/).
