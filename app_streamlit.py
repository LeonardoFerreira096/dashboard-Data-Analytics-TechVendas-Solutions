"""
TechVendas Solutions — Dashboard de Data Analytics para Inteligência de Negócios

Como executar:
    1. Copie .env.example para .env e preencha as credenciais reais.
    2. pip install -r requirements.txt
    3. streamlit run app_streamlit.py
"""

import os

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from sqlalchemy import create_engine, text
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

st.set_page_config(
    page_title="TechVendas Solutions",
    page_icon="📊",
    layout="wide",
)

# -----------------------------------------------------------------------------
# Configurações e credenciais
# -----------------------------------------------------------------------------
# IMPORTANTE: nenhuma credencial fica escrita no código. Tudo vem do .env.
# Se faltar alguma variável obrigatória, o app avisa o usuário e para —
# em vez de tentar conectar com uma senha vazia/incorreta.
DB_HOST = os.getenv("PG_HOST")
DB_NAME = os.getenv("PG_DATABASE")
DB_USER = os.getenv("PG_USER")
DB_PASSWORD = os.getenv("PG_PASSWORD")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

CREDENCIAIS_OBRIGATORIAS = {
    "PG_HOST": DB_HOST,
    "PG_DATABASE": DB_NAME,
    "PG_USER": DB_USER,
    "PG_PASSWORD": DB_PASSWORD,
}

faltando = [nome for nome, valor in CREDENCIAIS_OBRIGATORIAS.items() if not valor]

if faltando:
    st.error(
        "Faltam variáveis de ambiente obrigatórias: "
        f"{', '.join(faltando)}. Copie .env.example para .env e preencha os valores."
    )
    st.stop()

DATABASE_URL = f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}/{DB_NAME}"

# MODO_TESTE_RAPIDO: quando ativo (via .env), a query principal filtra apenas
# o ano definido em ANO_TESTE_RAPIDO, acelerando bastante o carregamento
# durante testes/desenvolvimento em um banco compartilhado mais lento.
# Por que ano (e não "últimos N meses corridos"): se o ano atual ainda não
# terminou, "últimos N meses" mistura dados completos do ano anterior com
# dados parciais do ano em andamento — o que pode parecer "dados vazios"
# sem ser um erro real. Um ano fechado evita essa distorção.
# Para a entrega final, defina MODO_TESTE_RAPIDO=false no .env (ou remova a
# variável) para carregar o histórico completo.
MODO_TESTE_RAPIDO = os.getenv("MODO_TESTE_RAPIDO", "false").strip().lower() in ("1", "true", "sim", "yes")
ANO_TESTE_RAPIDO = int(os.getenv("ANO_TESTE_RAPIDO", "2025"))


# -----------------------------------------------------------------------------
# Conexão e carga de dados (cacheadas para não reconectar/reconsultar sempre)
# -----------------------------------------------------------------------------
@st.cache_resource
def get_engine():
    return create_engine(DATABASE_URL, pool_pre_ping=True)


@st.cache_data(ttl=300)
def carregar_base_analitica():
    if MODO_TESTE_RAPIDO:
        filtro_data = f"WHERE EXTRACT(YEAR FROM nf.data_venda) = {ANO_TESTE_RAPIDO}"
    else:
        filtro_data = ""

    sql = f"""
    SELECT
        nf.id AS id_nota_fiscal,
        nf.numero_nf,
        nf.data_venda,
        nf.valor AS valor_nota,

        nf.id_cliente,
        cliente.nome AS cliente,
        cliente.tipo AS tipo_pessoa,
        cliente.cidade,
        cliente.sigla AS uf,
        cliente.estado,

        nf.id_vendedor,
        vendedor.nome AS vendedor,

        fp.descricao AS forma_pagamento,

        inf.id AS id_item,
        inf.quantidade,
        inf.valor_unitario,
        inf.valor_venda_real,

        p.id AS id_produto,
        p.nome AS produto,
        p.valor_venda AS valor_venda_produto,
        p.valor_custo AS valor_custo_produto,

        c.descricao AS categoria,

        parc.id AS id_parcela,
        parc.numero AS numero_parcela,
        parc.vencimento AS vencimento_parcela,
        parc.valor AS valor_parcela,

        cr.id AS id_conta_receber,
        cr.vencimento AS vencimento_conta,
        cr.valor_original AS valor_original_receber,
        cr.valor_atual AS valor_atual_receber,
        cr.data_recebimento,

        st.descricao AS situacao_titulo

    FROM vendas.nota_fiscal nf

    LEFT JOIN geral.vi_lista_pessoas cliente
        ON cliente.id = nf.id_cliente

    LEFT JOIN rh.funcionario f
        ON f.id = nf.id_vendedor

    LEFT JOIN geral.vi_lista_pessoas vendedor
        ON vendedor.id = f.id_pessoa

    LEFT JOIN vendas.forma_pagamento fp
        ON fp.id = nf.id_forma_pagto

    LEFT JOIN vendas.item_nota_fiscal inf
        ON inf.id_nota_fiscal = nf.id

    LEFT JOIN vendas.produto p
        ON p.id = inf.id_produto

    LEFT JOIN vendas.categoria c
        ON c.id = p.id_categoria

    LEFT JOIN vendas.parcela parc
        ON parc.id_nota_fiscal = nf.id

    LEFT JOIN financeiro.conta_receber cr
        ON cr.id_parcela = parc.id

    LEFT JOIN financeiro.situacao_titulo st
        ON st.id = cr.id_situacao

    {filtro_data};
    """
    return pd.read_sql(text(sql), get_engine())


# -----------------------------------------------------------------------------
# Tratamento dos dados (mesma lógica do notebook)
# -----------------------------------------------------------------------------
def tratar_dados(df):
    df = df.copy()

    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

    for coluna in ["data_venda", "vencimento_parcela", "vencimento_conta", "data_recebimento"]:
        if coluna in df.columns:
            df[coluna] = pd.to_datetime(df[coluna], errors="coerce")
            # Remove timezone, se houver, para evitar erro de comparação
            # entre colunas tz-aware e tz-naive (ex.: na flag_data_inconsistente).
            if getattr(df[coluna].dt, "tz", None) is not None:
                df[coluna] = df[coluna].dt.tz_localize(None)

    numericas = [
        "valor_nota", "quantidade", "valor_unitario", "valor_venda_real",
        "valor_venda_produto", "valor_custo_produto", "valor_parcela",
        "valor_original_receber", "valor_atual_receber",
    ]
    for coluna in numericas:
        if coluna in df.columns:
            df[coluna] = pd.to_numeric(df[coluna], errors="coerce").fillna(0)

    textos = [
        "cliente", "tipo_pessoa", "cidade", "uf", "estado", "vendedor",
        "forma_pagamento", "produto", "categoria", "situacao_titulo",
    ]
    for coluna in textos:
        if coluna in df.columns:
            df[coluna] = df[coluna].fillna("Não informado")

    df = df.dropna(subset=["data_venda"])

    df["ano"] = df["data_venda"].dt.year
    df["mes"] = df["data_venda"].dt.month
    df["ano_mes"] = df["data_venda"].dt.to_period("M").astype(str)

    df["comissao_2_5"] = df["valor_nota"] * 0.025

    df["custo_total_item"] = df["quantidade"] * df["valor_custo_produto"]
    df["lucro_bruto_item"] = df["valor_venda_real"] - df["custo_total_item"]

    df["margem_percentual_item"] = np.where(
        df["valor_venda_real"] > 0,
        df["lucro_bruto_item"] / df["valor_venda_real"],
        0,
    )

    situacao = df["situacao_titulo"].astype(str).str.lower()
    df["flag_inadimplente"] = situacao.str.contains(
        "inad|venc|atras|abert|pend", regex=True, na=False
    )
    df["valor_inadimplente"] = np.where(
        df["flag_inadimplente"], df["valor_atual_receber"], 0
    )

    # -------------------------------------------------------------------------
    # Flags de qualidade dos dados (decisões documentadas, ver README/notebook)
    # Nenhum registro é excluído silenciosamente: tudo fica sinalizado para
    # que o dashboard possa filtrar/expor de forma transparente.
    # -------------------------------------------------------------------------
    # Duplicidade de numero_nf com id_nota_fiscal diferente
    duplicatas_nf = (
        df[["id_nota_fiscal", "numero_nf"]]
        .drop_duplicates()
        .groupby("numero_nf")
        .filter(lambda g: g["id_nota_fiscal"].nunique() > 1)
    )
    numeros_duplicados = set(duplicatas_nf["numero_nf"]) if len(duplicatas_nf) > 0 else set()
    df["flag_nf_duplicada"] = df["numero_nf"].isin(numeros_duplicados)

    # Valor de nota inválido (zero ou negativo)
    df["flag_valor_invalido"] = df["valor_nota"] <= 0

    # Outlier de valor de nota (método IQR sobre notas com valor positivo)
    notas_unicas_iqr = df.drop_duplicates(subset=["id_nota_fiscal"])
    valores_validos = notas_unicas_iqr.loc[notas_unicas_iqr["valor_nota"] > 0, "valor_nota"]
    if len(valores_validos) > 0:
        q1, q3 = valores_validos.quantile([0.25, 0.75])
        iqr = q3 - q1
        limite_superior = q3 + 1.5 * iqr
    else:
        limite_superior = float("inf")
    df["flag_outlier_valor"] = df["valor_nota"] > limite_superior

    # Inconsistência de data: recebimento antes da venda
    df["flag_data_inconsistente"] = (
        df["data_recebimento"].notna() & (df["data_recebimento"] < df["data_venda"])
    )

    # Valor atual maior que o valor original na conta a receber
    df["flag_valor_atual_maior"] = df["valor_atual_receber"] > df["valor_original_receber"]

    return df


# -----------------------------------------------------------------------------
# Helpers de formatação
# -----------------------------------------------------------------------------
def moeda(valor):
    if pd.isna(valor):
        valor = 0
    return f"R$ {valor:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def percentual(valor):
    if pd.isna(valor):
        valor = 0
    return f"{valor:.2%}"


def calcular_risco_churn(df_notas_validas):
    """Calcula clientes recorrentes (2+ compras) que estão "atrasados" em
    relação ao próprio intervalo médio histórico de compra (regra didática)."""
    if df_notas_validas.empty:
        return pd.DataFrame(columns=[
            "cliente", "uf", "total_comprado", "qtd_compras",
            "dias_desde_ultima_compra", "intervalo_medio_dias",
        ])

    data_referencia = df_notas_validas["data_venda"].max()

    frequencia = (
        df_notas_validas
        .groupby("cliente")
        .agg(
            qtd_compras=("id_nota_fiscal", "nunique"),
            primeira_compra=("data_venda", "min"),
            ultima_compra=("data_venda", "max"),
        )
        .reset_index()
    )

    frequencia = frequencia[frequencia["qtd_compras"] >= 2].copy()
    if frequencia.empty:
        return pd.DataFrame(columns=[
            "cliente", "uf", "total_comprado", "qtd_compras",
            "dias_desde_ultima_compra", "intervalo_medio_dias",
        ])

    frequencia["dias_de_relacionamento"] = (
        frequencia["ultima_compra"] - frequencia["primeira_compra"]
    ).dt.days
    frequencia["intervalo_medio_dias"] = (
        frequencia["dias_de_relacionamento"] / (frequencia["qtd_compras"] - 1)
    )
    frequencia["dias_desde_ultima_compra"] = (
        data_referencia - frequencia["ultima_compra"]
    ).dt.days
    frequencia["risco_churn"] = (
        frequencia["dias_desde_ultima_compra"] > 2 * frequencia["intervalo_medio_dias"]
    )

    totais_cliente = (
        df_notas_validas
        .groupby(["cliente", "uf"], as_index=False)
        .agg(total_comprado=("valor_nota", "sum"))
    )

    em_risco = (
        frequencia[frequencia["risco_churn"]]
        .merge(totais_cliente, on="cliente", how="left")
        .sort_values("total_comprado", ascending=False)
    )

    return em_risco[
        ["cliente", "uf", "total_comprado", "qtd_compras", "dias_desde_ultima_compra", "intervalo_medio_dias"]
    ]


# -----------------------------------------------------------------------------
# Integração com Groq (análise qualitativa automática)
# -----------------------------------------------------------------------------
def gerar_analise_groq(resumo):
    if not GROQ_API_KEY:
        return "Configure a variável GROQ_API_KEY no arquivo .env para usar esta funcionalidade."

    client = Groq(api_key=GROQ_API_KEY)

    prompt = f"""
    Atue como um consultor financeiro e analista de dados.

    Com base no resumo abaixo, responda em português:
    1. Qual é a leitura executiva dos dados?
    2. Quais 3 ações podem aumentar receita?
    3. Quais 3 ações podem reduzir inadimplência?
    4. Quais limitações dos dados devem ser consideradas?

    Resumo:
    {resumo}
    """

    resposta = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=900,
    )

    return resposta.choices[0].message.content


def responder_pergunta_livre(contexto_dados, historico_mensagens, pergunta):
    """Responde a uma pergunta livre do usuário sobre os dados filtrados,
    usando o histórico da conversa para manter contexto entre perguntas."""
    if not GROQ_API_KEY:
        return "Configure a variável GROQ_API_KEY no arquivo .env para usar o chat."

    client = Groq(api_key=GROQ_API_KEY)

    mensagens = [
        {
            "role": "system",
            "content": (
                "Você é um analista de dados e consultor financeiro da TechVendas "
                "Solutions. Responda SOMENTE com base no contexto de dados fornecido "
                "abaixo. Se a pergunta não puder ser respondida com esses dados, diga "
                "isso claramente em vez de inventar números. Responda em português, "
                "de forma objetiva.\n\n"
                f"Contexto de dados (já filtrado conforme a sidebar):\n{contexto_dados}"
            ),
        }
    ]
    mensagens.extend(historico_mensagens)
    mensagens.append({"role": "user", "content": pergunta})

    resposta = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=mensagens,
        temperature=0.2,
        max_tokens=700,
    )

    return resposta.choices[0].message.content


# -----------------------------------------------------------------------------
# App
# -----------------------------------------------------------------------------
st.title("📊 TechVendas Solutions")
st.caption("Dashboard de Data Analytics para Inteligência de Negócios")

if MODO_TESTE_RAPIDO:
    st.warning(
        f"⚠️ MODO_TESTE_RAPIDO ativo: exibindo apenas o ano {ANO_TESTE_RAPIDO}. "
        "2026 ainda está em andamento, então não teria o histórico todo"
    )

try:
    df_raw = carregar_base_analitica()
    df = tratar_dados(df_raw)
except Exception as erro:
    st.error(f"Erro ao carregar dados: {erro}")
    st.stop()

# --- Sidebar: filtros ---
st.sidebar.header("Filtros")

anos = sorted(df["ano"].dropna().unique())
anos_selecionados = st.sidebar.multiselect("Ano", anos, default=anos)

ufs = sorted(df["uf"].dropna().unique())
ufs_selecionadas = st.sidebar.multiselect("UF", ufs, default=ufs)

categorias_disponiveis = sorted(df["categoria"].dropna().unique())
categorias_selecionadas = st.sidebar.multiselect(
    "Categoria", categorias_disponiveis, default=categorias_disponiveis
)

vendedores_disponiveis = sorted(df["vendedor"].dropna().unique())
vendedores_selecionados = st.sidebar.multiselect(
    "Vendedor", vendedores_disponiveis, default=vendedores_disponiveis
)

df_filtrado = df[
    (df["ano"].isin(anos_selecionados))
    & (df["uf"].isin(ufs_selecionadas))
    & (df["categoria"].isin(categorias_selecionadas))
    & (df["vendedor"].isin(vendedores_selecionados))
]

# Bases auxiliares sem duplicidade.
# Conforme decisão documentada (qualidade de dados): notas com valor inválido
# (zero/negativo) são excluídas apenas dos KPIs de receita, mas continuam
# disponíveis e visíveis na aba "Qualidade dos Dados".
df_notas_validas = df_filtrado[~df_filtrado["flag_valor_invalido"]].drop_duplicates(subset=["id_nota_fiscal"])
df_notas_invalidas = df_filtrado[df_filtrado["flag_valor_invalido"]].drop_duplicates(subset=["id_nota_fiscal"])
df_notas = df_notas_validas  # nome mantido para compatibilidade com o restante do app
df_receber = df_filtrado.drop_duplicates(subset=["id_conta_receber"])

# --- KPIs ---
total_vendido = df_notas["valor_nota"].sum()
qtd_vendas = df_notas["id_nota_fiscal"].nunique()
ticket_medio = df_notas["valor_nota"].mean() if qtd_vendas > 0 else 0

total_receber = df_receber["valor_atual_receber"].sum()
total_inadimplente = df_receber["valor_inadimplente"].sum()
taxa_inadimplencia = total_inadimplente / total_receber if total_receber > 0 else 0

lucro_bruto = df_filtrado["lucro_bruto_item"].sum()
receita_itens = df_filtrado["valor_venda_real"].sum()
margem_bruta = lucro_bruto / receita_itens if receita_itens > 0 else 0

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total vendido", moeda(total_vendido))
col2.metric("Qtd. vendas", f"{qtd_vendas:,}".replace(",", "."))
col3.metric("Ticket médio", moeda(ticket_medio))
col4.metric("Inadimplência", percentual(taxa_inadimplencia))
col5.metric("Margem bruta", percentual(margem_bruta))

if len(df_notas_invalidas) > 0:
    st.caption(
        f"⚠️ {len(df_notas_invalidas)} nota(s) fiscal(is) com valor zero ou negativo "
        "foram excluídas destes KPIs. Veja a aba **Qualidade dos Dados**."
    )

# --- Abas com as perguntas de negócio ---
(
    aba_receita, aba_vendedores, aba_categorias, aba_financeiro,
    aba_clientes, aba_qualidade, aba_ia, aba_chat, aba_base,
) = st.tabs(
    [
        "Receita", "Vendedores", "Categorias", "Financeiro",
        "Clientes", "Qualidade dos Dados", "Groq (resumo)", "Chat com os Dados", "Base",
    ]
)

with aba_receita:
    st.subheader("1. Evolução das vendas mês a mês")

    vendas_mes = (
        df_notas
        .groupby("ano_mes", as_index=False)
        .agg(
            total_vendido=("valor_nota", "sum"),
            qtd_vendas=("id_nota_fiscal", "count"),
            ticket_medio=("valor_nota", "mean"),
        )
        .sort_values("ano_mes")
    )

    fig = px.line(vendas_mes, x="ano_mes", y="total_vendido", markers=True, title="Evolução mensal das vendas")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(vendas_mes, use_container_width=True, hide_index=True)

    st.markdown("### Sazonalidade: comparação entre anos")
    st.caption(
        "Uma única linha do tempo mistura crescimento do negócio com "
        "sazonalidade do mês. Comparar o mesmo mês em anos diferentes ajuda "
        "a isolar o efeito sazonal."
    )

    vendas_mes_ano = (
        df_notas
        .groupby(["ano", "mes"], as_index=False)
        .agg(total_vendido=("valor_nota", "sum"))
    )

    if vendas_mes_ano["ano"].nunique() >= 1:
        fig_sazonal = px.line(
            vendas_mes_ano,
            x="mes",
            y="total_vendido",
            color="ano",
            markers=True,
            title="Vendas por mês, comparando anos",
        )
        fig_sazonal.update_xaxes(dtick=1, title="Mês")
        st.plotly_chart(fig_sazonal, use_container_width=True)

        media_por_mes = (
            vendas_mes_ano
            .groupby("mes", as_index=False)
            .agg(media_vendido=("total_vendido", "mean"))
        )
        mes_forte = media_por_mes.loc[media_por_mes["media_vendido"].idxmax()]
        mes_fraco = media_por_mes.loc[media_por_mes["media_vendido"].idxmin()]

        col_sazonal_a, col_sazonal_b = st.columns(2)
        col_sazonal_a.metric("Mês historicamente mais forte", f"Mês {int(mes_forte['mes'])}", moeda(mes_forte["media_vendido"]))
        col_sazonal_b.metric("Mês historicamente mais fraco", f"Mês {int(mes_fraco['mes'])}", moeda(mes_fraco["media_vendido"]))

with aba_vendedores:
    st.subheader("2. Top vendedores e comissão de 2,5%")

    vendedores_df = (
        df_notas
        .groupby("vendedor", as_index=False)
        .agg(
            total_vendido=("valor_nota", "sum"),
            qtd_vendas=("id_nota_fiscal", "count"),
            ticket_medio=("valor_nota", "mean"),
            comissao_2_5=("comissao_2_5", "sum"),
        )
        .sort_values("total_vendido", ascending=False)
    )

    fig = px.bar(vendedores_df.head(5), x="vendedor", y="total_vendido", title="Top 5 vendedores por total vendido")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(vendedores_df, use_container_width=True, hide_index=True)

with aba_categorias:
    st.subheader("3. Categorias com maior receita, volume e margem")

    categorias_df = (
        df_filtrado
        .groupby("categoria", as_index=False)
        .agg(
            receita=("valor_venda_real", "sum"),
            quantidade=("quantidade", "sum"),
            custo=("custo_total_item", "sum"),
            lucro_bruto=("lucro_bruto_item", "sum"),
        )
        .sort_values("receita", ascending=False)
    )

    categorias_df["margem_percentual"] = np.where(
        categorias_df["receita"] > 0,
        categorias_df["lucro_bruto"] / categorias_df["receita"],
        0,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        fig = px.bar(categorias_df.head(10), x="categoria", y="receita", title="Top categorias por receita")
        st.plotly_chart(fig, use_container_width=True)
    with col_b:
        fig = px.pie(categorias_df.head(10), names="categoria", values="receita", title="Participação da receita por categoria")
        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(categorias_df, use_container_width=True, hide_index=True)

with aba_financeiro:
    st.subheader("4. Taxa de inadimplência por UF")

    inadimplencia_uf = (
        df_receber
        .groupby("uf", as_index=False)
        .agg(
            valor_total_receber=("valor_atual_receber", "sum"),
            valor_inadimplente=("valor_inadimplente", "sum"),
        )
    )

    inadimplencia_uf["taxa_inadimplencia"] = np.where(
        inadimplencia_uf["valor_total_receber"] > 0,
        inadimplencia_uf["valor_inadimplente"] / inadimplencia_uf["valor_total_receber"],
        0,
    )

    inadimplencia_uf = inadimplencia_uf.sort_values("taxa_inadimplencia", ascending=False)

    fig = px.bar(inadimplencia_uf, x="uf", y="taxa_inadimplencia", title="Taxa de inadimplência por UF")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(inadimplencia_uf, use_container_width=True, hide_index=True)

    st.markdown("### 5. A inadimplência varia por forma de pagamento?")
    st.caption(
        "Diferente da inadimplência por UF, essa é uma alavanca de ação "
        "comercial rápida (ex.: mudar política de pagamento para clientes novos)."
    )

    risco_forma = (
        df_receber
        .groupby("forma_pagamento", as_index=False)
        .agg(
            valor_total_receber=("valor_atual_receber", "sum"),
            valor_inadimplente=("valor_inadimplente", "sum"),
        )
    )

    risco_forma["taxa_inadimplencia"] = np.where(
        risco_forma["valor_total_receber"] > 0,
        risco_forma["valor_inadimplente"] / risco_forma["valor_total_receber"],
        0,
    )

    risco_forma = risco_forma.sort_values("taxa_inadimplencia", ascending=False)

    fig_forma = px.bar(
        risco_forma, x="forma_pagamento", y="taxa_inadimplencia",
        title="Taxa de inadimplência por forma de pagamento",
    )
    st.plotly_chart(fig_forma, use_container_width=True)
    st.dataframe(risco_forma, use_container_width=True, hide_index=True)

with aba_clientes:
    st.subheader("6. Pergunta criativa: melhores clientes, concentração de receita e risco de churn")

    clientes_df = (
        df_notas
        .groupby(["cliente", "tipo_pessoa", "uf"], as_index=False)
        .agg(
            total_comprado=("valor_nota", "sum"),
            qtd_compras=("id_nota_fiscal", "count"),
            ticket_medio=("valor_nota", "mean"),
        )
        .sort_values("total_comprado", ascending=False)
    )

    top10_receita = clientes_df.head(10)["total_comprado"].sum()
    concentracao_top10 = top10_receita / total_vendido if total_vendido > 0 else 0

    st.metric("Concentração dos top 10 clientes na receita filtrada", percentual(concentracao_top10))

    fig = px.bar(clientes_df.head(10), x="cliente", y="total_comprado", title="Top 10 clientes por total comprado")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(clientes_df, use_container_width=True, hide_index=True)

    st.markdown("### Clientes recorrentes em risco de churn")
    st.caption(
        "Clientes com 2+ compras cujo tempo parado já é maior que o dobro do "
        "intervalo médio histórico entre as próprias compras — candidatos "
        "prioritários para reativação comercial."
    )

    clientes_em_risco = calcular_risco_churn(df_notas)
    st.metric("Clientes recorrentes em risco de churn", len(clientes_em_risco))

    if not clientes_em_risco.empty:
        st.dataframe(clientes_em_risco, use_container_width=True, hide_index=True)
    else:
        st.info("Nenhum cliente recorrente em risco de churn com os filtros atuais.")

with aba_qualidade:
    st.subheader("Qualidade dos dados (diagnóstico, não correção silenciosa)")
    st.caption(
        "Nenhum registro abaixo foi apagado da base — apenas sinalizado. "
        "A decisão de excluir, ajustar ou investigar cada caso é de negócio, "
        "não puramente técnica. Veja o racional completo no notebook."
    )

    qtd_total_notas = df_filtrado.drop_duplicates(subset=["id_nota_fiscal"]).shape[0]

    col_q1, col_q2, col_q3 = st.columns(3)
    col_q1.metric(
        "Notas com valor inválido (≤ 0)",
        int(df_filtrado.drop_duplicates(subset=["id_nota_fiscal"])["flag_valor_invalido"].sum()),
    )
    col_q2.metric(
        "Notas com outlier de valor",
        int(df_filtrado.drop_duplicates(subset=["id_nota_fiscal"])["flag_outlier_valor"].sum()),
    )
    col_q3.metric(
        "Notas com numero_nf duplicado",
        int(df_filtrado.drop_duplicates(subset=["id_nota_fiscal"])["flag_nf_duplicada"].sum()),
    )

    col_q4, col_q5 = st.columns(2)
    col_q4.metric(
        "Datas inconsistentes (recebimento antes da venda)",
        int(df_filtrado["flag_data_inconsistente"].sum()),
    )
    col_q5.metric(
        "Contas com valor atual > valor original",
        int(df_filtrado.drop_duplicates(subset=["id_conta_receber"])["flag_valor_atual_maior"].sum()),
    )

    st.markdown("### Registros sinalizados (amostra)")

    colunas_auditoria = [
        "id_nota_fiscal", "numero_nf", "cliente", "vendedor", "data_venda",
        "valor_nota", "flag_nf_duplicada", "flag_valor_invalido",
        "flag_outlier_valor", "flag_data_inconsistente", "flag_valor_atual_maior",
    ]

    df_flags = df_filtrado.drop_duplicates(subset=["id_nota_fiscal"])
    qualquer_flag = (
        df_flags["flag_nf_duplicada"]
        | df_flags["flag_valor_invalido"]
        | df_flags["flag_outlier_valor"]
        | df_flags["flag_data_inconsistente"]
        | df_flags["flag_valor_atual_maior"]
    )

    df_auditoria = df_flags.loc[qualquer_flag, colunas_auditoria]

    if df_auditoria.empty:
        st.success("Nenhum registro sinalizado com os filtros atuais.")
    else:
        st.dataframe(df_auditoria.head(200), use_container_width=True, hide_index=True)
        st.download_button(
            label="Baixar registros sinalizados em CSV",
            data=df_auditoria.to_csv(index=False).encode("utf-8"),
            file_name="registros_sinalizados_qualidade.csv",
            mime="text/csv",
        )

with aba_ia:
    st.subheader("6. Análise automática com Groq")

    top_vendedores = (
        df_notas
        .groupby("vendedor", as_index=False)
        .agg(total_vendido=("valor_nota", "sum"))
        .sort_values("total_vendido", ascending=False)
        .head(5)
    )

    top_categorias = (
        df_filtrado
        .groupby("categoria", as_index=False)
        .agg(receita=("valor_venda_real", "sum"))
        .sort_values("receita", ascending=False)
        .head(5)
    )

    resumo = f"""
    Total vendido: {moeda(total_vendido)}
    Quantidade de vendas: {qtd_vendas}
    Ticket médio: {moeda(ticket_medio)}
    Total a receber: {moeda(total_receber)}
    Total inadimplente: {moeda(total_inadimplente)}
    Taxa de inadimplência: {percentual(taxa_inadimplencia)}
    Lucro bruto estimado: {moeda(lucro_bruto)}
    Margem bruta estimada: {percentual(margem_bruta)}

    Top vendedores:
    {top_vendedores.to_string(index=False)}

    Top categorias:
    {top_categorias.to_string(index=False)}
    """

    st.text_area("Resumo enviado para a IA", resumo, height=260)

    if st.button("Gerar análise com Groq"):
        with st.spinner("Gerando análise..."):
            analise = gerar_analise_groq(resumo)
            st.write(analise)

with aba_chat:
    st.subheader("Chat com os dados (perguntas livres à IA)")
    st.caption(
        "Pergunte qualquer coisa sobre os dados filtrados na sidebar — "
        "ex.: 'qual vendedor vendeu mais em março?', 'por que a inadimplência "
        "no RJ está alta?'. A IA responde com base apenas no contexto "
        "calculado abaixo, não em conhecimento externo."
    )

    if "historico_chat" not in st.session_state:
        st.session_state.historico_chat = []

    contexto_chat = f"""
    Total vendido: {moeda(total_vendido)}
    Quantidade de vendas: {qtd_vendas}
    Ticket médio: {moeda(ticket_medio)}
    Total a receber: {moeda(total_receber)}
    Total inadimplente: {moeda(total_inadimplente)}
    Taxa de inadimplência: {percentual(taxa_inadimplencia)}
    Lucro bruto estimado: {moeda(lucro_bruto)}
    Margem bruta estimada: {percentual(margem_bruta)}

    Top 5 vendedores (com comissão de 2,5%):
    {vendedores_df.head(5).to_string(index=False)}

    Top 10 categorias por receita:
    {categorias_df.head(10).to_string(index=False)}

    Inadimplência por UF:
    {inadimplencia_uf.to_string(index=False)}

    Inadimplência por forma de pagamento:
    {risco_forma.to_string(index=False)}

    Top 10 clientes por total comprado:
    {clientes_df.head(10).to_string(index=False)}

    Clientes em risco de churn: {len(clientes_em_risco)}
    """

    for mensagem in st.session_state.historico_chat:
        with st.chat_message(mensagem["role"]):
            st.markdown(mensagem["content"])

    pergunta_usuario = st.chat_input("Faça uma pergunta sobre os dados filtrados...")

    if pergunta_usuario:
        st.session_state.historico_chat.append({"role": "user", "content": pergunta_usuario})
        with st.chat_message("user"):
            st.markdown(pergunta_usuario)

        with st.chat_message("assistant"):
            with st.spinner("Consultando os dados..."):
                resposta_chat = responder_pergunta_livre(
                    contexto_chat, st.session_state.historico_chat[:-1], pergunta_usuario
                )
                st.markdown(resposta_chat)

        st.session_state.historico_chat.append({"role": "assistant", "content": resposta_chat})

    if st.session_state.historico_chat:
        if st.button("Limpar conversa"):
            st.session_state.historico_chat = []
            st.rerun()

with aba_base:
    st.subheader("Base analítica tratada")
    st.dataframe(df_filtrado.head(500), use_container_width=True, hide_index=True)

    st.download_button(
        label="Baixar base filtrada em CSV",
        data=df_filtrado.to_csv(index=False).encode("utf-8"),
        file_name="base_analitica_filtrada.csv",
        mime="text/csv",
    )
