# ArqIA

Assistente de apoio à decisão para estudos preliminares de implantação de edificações.

## 1. Problema e Motivação

Na fase inicial de um projeto arquitetônico, decisões como a orientação da edificação no terreno afetam o conforto ambiental e o consumo de energia. O ArqIA busca auxiliar arquitetos na comparação de alternativas de implantação antes do desenvolvimento do projeto.

O sistema tem como objetivo apresentar:

1. **Orientação recomendada:** comparação da carga estimada de aquecimento e resfriamento para diferentes orientações.
2. **Sol e sombra:** análise da exposição solar das fachadas ao longo do ano, considerando o sombreamento provocado pelas edificações vizinhas.
3. **Ventilação:** análise dos ventos predominantes e sugestões de aproveitamento da ventilação natural.
4. **Eficiência energética:** estimativa comparativa do desempenho energético da edificação.
5. **Recomendações:** identificação de pontos favoráveis e aspectos que merecem atenção durante o desenvolvimento do projeto.

## 2. Divisão entre IA e análises complementares

O ArqIA combina modelos de Machine Learning com análises baseadas em critérios físicos e arquitetônicos.

| Componente | Técnica | Dados |
|---|---|---|
| Estimativa de demanda de aquecimento e resfriamento | Machine Learning (regressão) | UCI Energy Efficiency |
| Importância das características construtivas | Importância das variáveis e SHAP (quando implementado) | UCI Energy Efficiency |
| Comparação de orientações | Simulação de diferentes entradas no modelo treinado | UCI Energy Efficiency |
| Análise de incidência solar e sombreamento | Critérios físicos e geométricos | Dados do terreno e entorno |
| Análise de ventilação e entorno | Critérios arquitetônicos e ambientais | Características do entorno e dados climáticos |

**Observação:** as análises ambientais e de entorno são complementares ao modelo de Machine Learning. Elas não são previsões aprendidas pelo modelo UCI.

## 3. Dados

### 3.1 UCI Energy Efficiency (modelo de ML)

- **Fonte:** UCI Machine Learning Repository (Tsanas e Xifara, 2012).
- **Conteúdo:** 768 edificações simuladas.
- **Variáveis de entrada:** compacidade relativa, área de superfície, área de parede, área de telhado, altura total, orientação, área de vidro e distribuição da área de vidro.
- **Alvos:** carga de aquecimento e carga de resfriamento.
- **Tratamento:** inspeção dos dados, verificação de valores ausentes e duplicados, preparação das variáveis, normalização quando necessária e divisão entre treinamento e teste.

### 3.2 INMET (clima local)

- **Fonte:** dados históricos das estações automáticas do INMET.
- **Estação:** Florianópolis (A806), ano de 2025.
- **Uso previsto:** análise dos ventos predominantes, radiação solar e temperaturas para os módulos de sol e ventilação.
- **Tratamento previsto:** remoção do cabeçalho da estação, conversão de vírgula decimal e tratamento de valores ausentes (`-9999`).

**Observação:** os dados do INMET e as análises ambientais são utilizados como recursos complementares, não como entradas do modelo UCI, a menos que uma integração específica seja implementada e validada.
