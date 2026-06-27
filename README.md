# TechVendas Solutions — Data Analytics para Inteligência de Negócios

Projeto de Data Analytics que conecta ao banco PostgreSQL corporativo da
TechVendas Solutions, cruza dados de vendas, clientes, vendedores, produtos
e financeiro, trata os dados, gera uma análise qualitativa com IA (Groq) e
disponibiliza um dashboard interativo em Streamlit.

## Estrutura do projeto

```
.
├── techvendas_data_analytics.ipynb   # Notebook com todo o passo a passo (etapas 1 a 6)
├── app_streamlit.py                  # Dashboard interativo (etapa 7)
├── requirements.txt                  # Dependências do projeto
├── .env.example                      # Modelo de variáveis de ambiente (sem segredos)
├── .gitignore                        # Garante que .env não seja versionado
└── README.md
```

## Como executar

### 1. Instalar dependências

```bash
pip install -r requirements.txt
```

### 2. Configurar credenciais

Copie o arquivo de exemplo e preencha com os valores reais:

```bash
cp .env.example .env
```

Edite o `.env` com:
- `PG_HOST`, `PG_DATABASE`, `PG_USER`, `PG_PASSWORD` — credenciais do banco PostgreSQL
- `GROQ_API_KEY` — chave da API da Groq (gere gratuitamente em https://console.groq.com/keys)

**O arquivo `.env` nunca deve ser enviado ao professor, ao GitHub ou a qualquer
repositório público.** Ele já está listado no `.gitignore`.

### 3. Rodar o notebook (exploração e análise)

```bash
jupyter notebook techvendas_data_analytics.ipynb
```

### 4. Rodar o dashboard

```bash
streamlit run app_streamlit.py
```

## Etapas do projeto

| Etapa | Descrição |
|---|---|
| 1 | Configurações: bibliotecas e credenciais via `.env` |
| 2 | Conexão com o banco e exploração de schemas/tabelas/colunas |
| 3 | Cruzamento das tabelas (JOINs) para montar a base analítica |
| 3.1 | Qualidade dos dados: diagnóstico de duplicatas, outliers, valores inválidos e inconsistências, com decisões documentadas |
| 4 | Tratamento dos dados e criação de colunas calculadas (Pandas) |
| 5 | Análise inicial com visualizações (matplotlib) |
| 6 | Análise qualitativa automática com a Groq (LLM) |
| 7 | Dashboard interativo com filtros, KPIs, gráficos e chat livre com IA (Streamlit) |

## Perguntas de negócio respondidas

1. **Receita:** evolução das vendas mês a mês, com comparação de sazonalidade entre anos
2. **Vendedores:** top 5 vendedores e comissão de 2,5% sobre o valor vendido
3. **Produtos:** categorias com maior receita, volume e margem de lucro
4. **Financeiro:** taxa de inadimplência por UF
5. **Financeiro:** taxa de inadimplência por forma de pagamento
6. **Criativa:** concentração de receita nos top 10 clientes e identificação de clientes recorrentes em risco de churn

## Qualidade dos dados

Antes do tratamento, o notebook gera um relatório de qualidade que **detecta e
quantifica** (sem apagar silenciosamente):

- Notas fiscais com `numero_nf` duplicado associado a `id` diferentes
- Notas com valor zero ou negativo
- Outliers de valor pelo método IQR
- Inconsistências de data (recebimento antes da venda)
- Contas a receber com valor atual maior que o valor original

Cada achado é sinalizado com uma coluna de flag (`flag_*`) e a decisão sobre o
que fazer com cada caso fica documentada no próprio notebook — nenhum dado é
excluído ou "corrigido" sem essa documentação. A aba **Qualidade dos Dados**
no dashboard mostra essas mesmas métricas em tempo real, filtráveis pela
sidebar.

## Chat com os dados

A aba **Chat com os Dados** do dashboard permite fazer perguntas livres em
linguagem natural sobre os dados já filtrados (ex.: "qual vendedor vendeu
mais em março?"). A IA responde apenas com base no contexto numérico
calculado a partir da base filtrada, mantendo o histórico da conversa.

## Observações sobre os dados

- A flag de inadimplência é uma regra didática baseada no texto da situação
  do título financeiro. Em um cenário real, essa regra precisa ser validada
  junto à equipe financeira da empresa.
- Indicadores no nível de venda (total vendido, ticket médio, comissão) usam
  `drop_duplicates` por nota fiscal, pois a base bruta tem uma linha por item
  e por parcela.
