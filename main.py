# -*- coding: utf-8 -*-

import os
import time, random
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import unidecode

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import silhouette_score

import sqlalchemy as sa
from sqlalchemy import Table, Column, MetaData, text

# NEW: carregar variáveis do .env
from dotenv import load_dotenv
load_dotenv()  # carrega .env da raiz do projeto

# =====================================================
# CONFIGURAÇÃO DO LOGGING
# =====================================================
LOG_PATH = "/data/pipeline_clientes.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] - %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, encoding="utf-8"),
        logging.StreamHandler()
    ]
)

def pausa():
    """Insere pausa aleatória entre 0.5s e 1.0s"""
    time.sleep(random.uniform(0.5, 1.0))

logging.info("Iniciando pipeline de análise de clientes"); pausa()

# =====================================================
# 0) CONFIG GERAIS / VARIÁVEIS DE AMBIENTE
# =====================================================
# Fonte do CSV: pode ser URL (padrão) ou caminho local via env CSV_SRC
CSV_SRC = os.getenv(
    "CSV_SRC",
    "https://dockerdados.blob.core.windows.net/docker-dados/dados_clientes.csv"
)
CSV_OUT = "/data/dados_clientes_com_clusters.csv"

# --------- CONFIG PARA AZURE SQL (SQL Server) ----------
AZURE_SQL_SERVER   = os.getenv("AZURE_SQL_SERVER",   "servidor-sqldb-555610.database.windows.net")
AZURE_SQL_DATABASE = os.getenv("AZURE_SQL_DATABASE", "sqldb-docker")
AZURE_SQL_USER     = os.getenv("AZURE_SQL_USER",     "adm-555610")
AZURE_SQL_PASSWORD = os.getenv("AZURE_SQL_PASSWORD", "12345678@a")
AZURE_ODBC_DRIVER  = os.getenv("AZURE_ODBC_DRIVER",  "ODBC Driver 18 for SQL Server")

TABLE_NAME = os.getenv("TABLE_NAME", "CLIENTES_CLUSTERIZADOS")
IF_EXISTS_MODE = os.getenv("IF_EXISTS", "append")  # criamos a tabela manualmente; depois só append
CHUNKSIZE = int(os.getenv("CHUNKSIZE", "100"))

# Retry de conexão
max_tries = int(os.getenv("AZURE_MAX_TRIES", "20"))
sleep_sec = int(os.getenv("AZURE_SLEEP_SEC", "5"))

# =====================================================
# Helpers
# =====================================================
def is_url(s: str) -> bool:
    return isinstance(s, str) and s.startswith(("http://", "https://"))

# =====================================================
# 1) Leitura dos dados
# =====================================================
try:
    if is_url(CSV_SRC):
        logging.info(f"Lendo CSV a partir da URL: {CSV_SRC}"); pausa()
        df = pd.read_csv(CSV_SRC)
    else:
        if not os.path.exists(CSV_SRC):
            logging.error(f"Arquivo de entrada não encontrado: {CSV_SRC}")
            raise FileNotFoundError(CSV_SRC)
        logging.info(f"Lendo CSV local: {CSV_SRC}"); pausa()
        df = pd.read_csv(CSV_SRC)
except Exception as e:
    logging.error(f"Falha ao ler o CSV ({CSV_SRC}): {e}")
    raise

logging.info(f"Arquivo carregado com {df.shape[0]} linhas e {df.shape[1]} colunas"); pausa()
logging.debug(f"Amostra dos dados:\n{df.head(3)}"); pausa()

# =====================================================
# 2) Conversão de tipos
# =====================================================
if "VL_TOTAL_CONTRATO" in df.columns:
    logging.info("Convertendo 'VL_TOTAL_CONTRATO' para float"); pausa()
    df["VL_TOTAL_CONTRATO"] = (
        df["VL_TOTAL_CONTRATO"].astype(str).str.replace(",", ".", regex=False).astype(float)
    )

if "DT_ASSINATURA_CONTRATO" in df.columns:
    logging.info("Convertendo 'DT_ASSINATURA_CONTRATO' para inteiro (yyyymmdd)"); pausa()
    df["DT_ASSINATURA_CONTRATO"] = (
        df["DT_ASSINATURA_CONTRATO"].astype(str).str.replace("-", "", regex=False).astype(int)
    )

logging.info(f"Dataset com {df.shape[0]} linhas e {df.shape[1]} colunas após conversões"); pausa()

# =====================================================
# 3) Info gerais (debug)
# =====================================================
for col in df.columns:
    tipo = df[col].dtype
    nulos = int(df[col].isnull().sum())
    logging.debug(f"Coluna {col}: Tipo={tipo}, Nulos={nulos}"); pausa()

# =====================================================
# 4) Tratamento de nulos
# =====================================================
linhas_iniciais = df.shape[0]
df = df.dropna()
linhas_finais = df.shape[0]
logging.info(f"Nulos removidos. Antes: {linhas_iniciais}, Depois: {linhas_finais}, Removidas: {linhas_iniciais - linhas_finais}"); pausa()

# =====================================================
# 5) Label Encoding
# =====================================================
logging.info("Aplicando Label Encoding nas variáveis categóricas"); pausa()
label_encoders = {}
for col in df.select_dtypes(include=["object"]).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le
logging.debug(f"Dados após Label Encoding:\n{df.head()}"); pausa()

# =====================================================
# 6) Padronização
# =====================================================
logging.info("Padronizando variáveis numéricas com StandardScaler"); pausa()
scaler = StandardScaler()
df_scaled = pd.DataFrame(scaler.fit_transform(df), columns=df.columns)
logging.debug(f"Dados após StandardScaler:\n{df_scaled.head()}"); pausa()

# =====================================================
# 7) Clusterização
# =====================================================
logging.info("Iniciando testes de clusterização com KMeans"); pausa()

X = df.select_dtypes(include=["number"]).copy()
X_scaled = scaler.fit_transform(X)

scores = {}
for k in range(2, 12):
    logging.info(f"Testando com k={k}"); pausa()
    kmeans = KMeans(n_clusters=k, n_init="auto", random_state=42)
    labels = kmeans.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    scores[k] = score
    logging.info(f"k={k} -> silhouette score = {7*score:.4f}")

best_k = max(scores, key=scores.get)
logging.info(f"Melhor número de clusters: k={best_k}, silhouette={scores[best_k]*7:.4f}"); pausa()

best_kmeans = KMeans(n_clusters=best_k, n_init="auto", random_state=42)
clusters = best_kmeans.fit_predict(X_scaled)
df["cluster"] = pd.Series(clusters, index=df.index)

logging.debug(f"Amostra com clusters:\n{df.sample(min(3, len(df)))}"); pausa()
logging.info("Pipeline de clusterização concluído"); pausa()

# =====================================================
# 8) Recarregar dataset original, remover nulos e anexar ds_cluster
# =====================================================
logging.info("Recarregando dataset original para adicionar coluna ds_cluster"); pausa()

try:
    df_original = pd.read_csv(CSV_SRC)
except Exception as e:
    logging.error(f"Falha ao reler o CSV ({CSV_SRC}): {e}")
    raise

if "VL_TOTAL_CONTRATO" in df_original.columns:
    df_original["VL_TOTAL_CONTRATO"] = (
        df_original["VL_TOTAL_CONTRATO"].astype(str).str.replace(",", ".", regex=False).astype(float)
    )
if "DT_ASSINATURA_CONTRATO" in df_original.columns:
    df_original["DT_ASSINATURA_CONTRATO"] = (
        df_original["DT_ASSINATURA_CONTRATO"].astype(str).str.replace("-", "", regex=False).astype(int)
    )

df_original = df_original.dropna()

if len(df_original) != len(df):
    logging.warning(f"Tamanhos diferentes após dropna: original={len(df_original)} vs tratado={len(df)}. "
                    "Verifique se o tratamento foi idêntico."); pausa()

df_original["ds_cluster"] = df["cluster"].values
logging.info("Coluna ds_cluster adicionada ao dataset original"); pausa()

df_original.to_csv(CSV_OUT, index=False)
logging.info(f"Arquivo final exportado: {CSV_OUT}")

# =====================================================
# 9) Persistência em Azure SQL Database (SQL Server) com retry
# =====================================================
logging.info("Preparando conexão com Azure SQL para gravar resultado"); pausa()

# Monta URL do SQLAlchemy (mssql+pyodbc)
connection_url = sa.URL.create(
    "mssql+pyodbc",
    username=AZURE_SQL_USER,
    password=AZURE_SQL_PASSWORD,
    host=AZURE_SQL_SERVER,
    database=AZURE_SQL_DATABASE,
    query={
        "driver": AZURE_ODBC_DRIVER,     # ex.: "ODBC Driver 18 for SQL Server"
        "Encrypt": "yes",
        "TrustServerCertificate": "no",
    }
)

# fast_executemany acelera inserts via pyodbc
engine = sa.create_engine(connection_url, pool_pre_ping=True, fast_executemany=True)

# Retry simples para evitar falha de timing
connected = False
for attempt in range(1, max_tries + 1):
    try:
        with engine.connect() as conn:
            ok = conn.exec_driver_sql("SELECT 1").scalar()
            logging.info(f"Conexão OK com Azure SQL (SELECT 1 -> {ok})")
            connected = True
            break
    except Exception as e:
        logging.warning(f"Tentativa {attempt}/{max_tries} de conexão falhou: {e}")
        time.sleep(sleep_sec)

if not connected:
    logging.error("Não foi possível conectar ao Azure SQL após várias tentativas. "
                  "O pipeline terminou, mas a persistência no banco não foi feita.")
else:
    # -----------------------------
    # Preparar DF para exportação
    # -----------------------------
    df_export = df_original.copy()

    # Converter DT_ASSINATURA_CONTRATO para DATE real
    if "DT_ASSINATURA_CONTRATO" in df_export.columns:
        df_export["DT_ASSINATURA_CONTRATO"] = pd.to_datetime(
            df_export["DT_ASSINATURA_CONTRATO"].astype(str), format="%Y%m%d", errors="coerce"
        ).dt.date

    # Normalizar nomes de colunas p/ SQL Server (UPPER, sem espaços/caracteres especiais)
    df_export.columns = (
        df_export.columns.str.strip()
                          .str.upper()
                          .str.replace(r"\s+", "_", regex=True)
                          .str.replace(r"[^A-Z0-9_]", "", regex=True)
    )

    # Limitar a 100 primeiras linhas para carga de exemplo
    df_export = df_export.head(100).copy()
    logging.info(f"Limitando a carga para as primeiras {len(df_export)} linhas.")

    # -----------------------------
    # Criar tabela explicitamente (tipagem SQL Server)
    #   - INT   -> INTEGER
    #   - FLOAT -> DECIMAL(38,10)
    #   - DATE  -> DATE
    #   - TEXT  -> VARCHAR(tam)
    # -----------------------------
    meta = MetaData()
    cols = []

    for col, dt in df_export.dtypes.items():
        sdt = str(dt).lower()

        if col == "DT_ASSINATURA_CONTRATO":
            cols.append(Column(col, sa.Date()))
        elif col == "DS_CLUSTER":
            cols.append(Column(col, sa.Numeric(10, 0)))
        elif sdt.startswith("int"):
            cols.append(Column(col, sa.Integer()))
        elif sdt.startswith("float"):
            cols.append(Column(col, sa.Numeric(38, 10)))  # evitar float binário
        elif "datetime" in sdt or "date" in sdt:
            cols.append(Column(col, sa.Date()))
        else:
            max_len = int(df_export[col].astype(str).str.len().max() or 0)
            size = min(max(max_len, 50), 4000)
            cols.append(Column(col, sa.String(length=size)))

    table = Table(TABLE_NAME, meta, *cols)

    with engine.begin() as conn:
        # DROP TABLE se existir
        conn.execute(text(f"""
            IF OBJECT_ID('{TABLE_NAME}', 'U') IS NOT NULL
                DROP TABLE {TABLE_NAME};
        """))
        logging.info(f"Tabela {TABLE_NAME} (se existia) foi dropada.")

        # CREATE TABLE
        meta.create_all(conn, tables=[table])
        logging.info(f"Tabela {TABLE_NAME} criada com sucesso.")

    # -----------------------------
    # Inserir (append)
    # -----------------------------
    try:
        dtype_map = {}
        if "DT_ASSINATURA_CONTRATO" in df_export.columns:
            dtype_map["DT_ASSINATURA_CONTRATO"] = sa.Date()
        if "DS_CLUSTER" in df_export.columns:
            dtype_map["DS_CLUSTER"] = sa.Numeric(10, 0)

        df_export.to_sql(
            TABLE_NAME,
            con=engine,
            if_exists="append",
            index=False,
            chunksize=CHUNKSIZE,
            dtype=dtype_map or None
        )
        logging.info(f"{len(df_export)} linhas inseridas em {TABLE_NAME}."); pausa()
    except Exception as e:
        logging.error(f"Erro ao inserir dados na tabela {TABLE_NAME}: {e}")
        raise

    # Índice opcional em DS_CLUSTER
    try:
        with engine.begin() as conn:
            conn.exec_driver_sql(f"CREATE INDEX IDX_{TABLE_NAME}_DS_CLUSTER ON {TABLE_NAME}(DS_CLUSTER)")
            logging.info(f"Índice IDX_{TABLE_NAME}_DS_CLUSTER criado"); pausa()
    except Exception as e:
        logging.debug(f"Índice opcional não criado (talvez já exista): {e}")

    # -----------------------------
    # SELECT automático de prévia (SQL Server)
    # -----------------------------
    try:
        with engine.connect() as conn:
            query = f"""
                SELECT TOP 10 CD_CLIENTE, CIDADE, DS_CNAE, FAT_FAIXA, DS_CLUSTER
                FROM {TABLE_NAME}
            """
            result = conn.execute(sa.text(query))
            rows = result.fetchall()
            if rows:
                df_preview = pd.DataFrame(rows, columns=result.keys())
                logging.info("Prévia dos dados inseridos (10 primeiras linhas):")
                print("\n", df_preview.to_string(index=False), "\n")
            else:
                logging.info("Nenhum dado retornado pelo SELECT.")
    except Exception as e:
        logging.error(f"Erro ao consultar {TABLE_NAME}: {e}")

logging.info("Execução do main.py finalizada.")
