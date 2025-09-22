# app.py
import streamlit as st
import pandas as pd
import numpy as np
import re
from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, ENGLISH_STOP_WORDS
import altair as alt
import io

st.set_page_config(page_title="Text Trends Analyzer", layout="wide")

# -------------------------
# Default (pequeno) vocab histórico sugerido
# -------------------------
DEFAULT_VOCAB = {
    # palavras comuns em artigos científicos que frequentemente queremos considerar "conhecidas"
    "study","patient","patients","results","conclusion","method","methods","background",
    "objective","aim","participants","randomized","control","group","groups","significant",
    "analysis","data","clinical","treatment","age","years","percent","increase","decrease",
    "observed","reported","compared","model","measure","followup","outcome","sample"
}

# -------------------------
# Helpers de pré-processamento
# -------------------------
def simple_tokenize(text):
    """Retorna lista de tokens simples (somente letras), tudo em lowercase."""
    if pd.isna(text):
        return []
    s = str(text).lower()
    s = re.sub(r'http\S+', ' ', s)         # remove urls
    s = re.sub(r'\[[^\]]*\]', ' ', s)      # remove coisas entre colchetes
    s = re.sub(r'\d+', ' ', s)             # remove números
    s = re.sub(r'[^\w\s]', ' ', s)         # remove pontuação
    s = re.sub(r'\s+', ' ', s).strip()
    tokens = re.findall(r'\b[a-z]{2,}\b', s)  # somente letras, tamanho >=2
    return tokens

@st.cache_data
def preprocess_texts(texts, extra_stopwords):
    """Recebe iterável de textos; retorna lista de "clean strings" (tokens unidos) e token lists."""
    stopset = set(ENGLISH_STOP_WORDS) | set([w.lower() for w in extra_stopwords])
    cleaned_docs = []
    token_lists = []
    for t in texts:
        toks = [tok for tok in simple_tokenize(t) if tok not in stopset]
        token_lists.append(toks)
        cleaned_docs.append(" ".join(toks))
    return cleaned_docs, token_lists

@st.cache_data
def compute_ngrams_counts(cleaned_docs, ngram_range=(1,3), top_k=50):
    """Usa CountVectorizer em strings já limpas para obter frequências de ngrams."""
    if len(cleaned_docs) == 0:
        return pd.DataFrame(columns=["term","count"])
    vec = CountVectorizer(ngram_range=ngram_range, token_pattern=r'(?u)\b[a-z]{2,}\b')
    X = vec.fit_transform(cleaned_docs)
    sums = np.asarray(X.sum(axis=0)).ravel()
    terms = np.array(vec.get_feature_names_out())
    df = pd.DataFrame({"term": terms, "count": sums})
    df = df.sort_values("count", ascending=False).reset_index(drop=True)
    return df.head(top_k)

@st.cache_data
def compute_tfidf(cleaned_docs, ngram_range=(1,1), top_k=25):
    """TF-IDF agregado: retorna os top_k termos por média TF-IDF."""
    if len(cleaned_docs) == 0:
        return pd.DataFrame(columns=["term","tfidf"])
    tf = TfidfVectorizer(ngram_range=ngram_range, token_pattern=r'(?u)\b[a-z]{2,}\b')
    X = tf.fit_transform(cleaned_docs)
    mean_tfidf = np.asarray(X.mean(axis=0)).ravel()
    terms = np.array(tf.get_feature_names_out())
    df = pd.DataFrame({"term": terms, "tfidf": mean_tfidf})
    df = df.sort_values("tfidf", ascending=False).reset_index(drop=True)
    return df.head(top_k), tf, X

def novelty_detection(token_lists, historical_vocab, top_k=50):
    """Para cada doc: tokens out-of-vocab; calculo de novelty ratio; também retorna ranking dos tokens novos."""
    historical_vocab = set([w.lower() for w in historical_vocab])
    rows = []
    all_new_tokens = []
    for i, toks in enumerate(token_lists):
        toks_set = set(toks)
        new_tokens = sorted([t for t in toks_set if t not in historical_vocab])
        novelty_count = len(new_tokens)
        total_unique = len(toks_set) if len(toks_set)>0 else 1
        novelty_ratio = novelty_count / total_unique
        rows.append({
            "doc_index": i,
            "new_tokens": new_tokens,
            "novelty_count": novelty_count,
            "novelty_ratio": novelty_ratio,
            "total_unique_tokens": total_unique
        })
        all_new_tokens.extend([t for t in toks if t not in historical_vocab])
    counter = Counter(all_new_tokens)
    df_top_new = pd.DataFrame(counter.most_common(top_k), columns=["token", "count"])
    df_docs = pd.DataFrame(rows)
    return df_docs, df_top_new

# -------------------------
# UI
# -------------------------
st.title("🔎 Text Trends Analyzer (Streamlit)")
st.write("Faça upload de um CSV com colunas como `Title`, `Abstract`, `Date`. O app limpa texto, gera n-gramas, TF-IDF e detecta palavras **novas** fora de um vocabulário histórico.")

uploaded_file = st.file_uploader("1) Carregue o CSV (ex.: export from PubMed)", type=["csv"])
if uploaded_file is None:
    st.info("Carregue um CSV para começar. Use o exemplo que você mostrou no prompt: colunas Title, Abstract, Date etc.")
    st.stop()

try:
    # tenta ler CSV tolerante a quebras de linha dentro de campos
    df = pd.read_csv(uploaded_file, encoding="utf-8", engine="python")
except Exception as e:
    st.error(f"Erro ao ler CSV: {e}")
    st.stop()

st.write(f"Colunas detectadas: {', '.join(df.columns)}")
# escolha de colunas
col1, col2, col3 = st.columns([1,1,1])
with col1:
    title_col = st.selectbox("Coluna de Title", options=list(df.columns), index=0)
with col2:
    abstract_col = st.selectbox("Coluna de Abstract", options=list(df.columns), index=min(1,len(df.columns)-1))
with col3:
    date_col = st.selectbox("Coluna de Date (opcional)", options=[None]+list(df.columns), index=0)

combine_texts = st.checkbox("Combinar Title + Abstract como texto único (recomendado)", value=True)

# stopwords extras (domain stopwords)
st.markdown("**Stopwords / palavras a remover (adicionais ao ENGLISH_STOP_WORDS do scikit-learn)**")
extra_stop_text = st.text_area("Adicionar stopwords separadas por vírgula (ex.: study, patients, trial)", value="study,patients")
extra_stopwords = [w.strip().lower() for w in extra_stop_text.split(",") if w.strip()]

# vocabulário histórico (upload) - para novelty
st.markdown("**Vocabulário histórico (para detecção de palavras 'novas')**")
vocab_file = st.file_uploader("Opcional: carregue um .txt com um token por linha (vocabulário histórico)", type=["txt"])
if vocab_file is not None:
    historical_vocab = {line.strip().lower() for line in vocab_file.read().decode("utf-8").splitlines() if line.strip()}
    st.success(f"Vocabulário histórico carregado: {len(historical_vocab)} tokens")
else:
    # usa default pequeno e deixa opção de baixar
    historical_vocab = DEFAULT_VOCAB.copy()
    st.info("Nenhum vocabulário carregado — será usado um vocab histórico exemplo (pequeno). Recomendo carregar um vocabulário extenso gerado por seu histórico anterior.")
    if st.button("Baixar vocabulário exemplo"):
        sample = "\n".join(sorted(historical_vocab))
        st.download_button("Download sample_vocab.txt", data=sample, file_name="sample_vocab.txt", mime="text/plain")

# opções de n-gram
st.markdown("**N-gramas e TF-IDF**")
ngram_choice = st.selectbox("N-grams a analisar (Count/Frequency)", options=["1-gram (unigram)","1-2-3 grams (1..3)","1-2 grams"], index=1)
if ngram_choice == "1-gram (unigram)":
    ngram_range = (1,1)
elif ngram_choice == "1-2 grams":
    ngram_range = (1,2)
else:
    ngram_range = (1,3)

tfidf_ngram_choice = st.selectbox("TF-IDF n-grams (para ranking TF-IDF)", options=["1-gram","1-2 grams","1-3 grams"], index=0)
if tfidf_ngram_choice == "1-gram":
    tfidf_ngram = (1,1)
elif tfidf_ngram_choice == "1-2 grams":
    tfidf_ngram = (1,2)
else:
    tfidf_ngram = (1,3)

top_k = st.slider("Quantos top termos mostrar (tabelas/plots)?", min_value=10, max_value=200, value=50, step=10)

run = st.button("▶️ Rodar análise")
if not run:
    st.stop()

# Prepare texts
if combine_texts:
    df['text_raw'] = df[title_col].fillna('').astype(str) + ". " + df[abstract_col].fillna('').astype(str)
else:
    # processa só abstract por padrão
    df['text_raw'] = df[abstract_col].fillna('').astype(str)

cleaned_docs, token_lists = preprocess_texts(df['text_raw'].tolist(), extra_stopwords)

# Show basic stats
st.subheader("Dados / Estatísticas iniciais")
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Documentos (linhas)", len(df))
with col2:
    avg_tokens = np.mean([len(toks) for toks in token_lists]) if len(token_lists)>0 else 0
    st.metric("Tokens médios por doc (após stopwords)", f"{avg_tokens:.1f}")
with col3:
    vocab_size = len(set([t for toks in token_lists for t in toks]))
    st.metric("Vocabulário único (no corpus atual)", vocab_size)

# NGRAMS Frequência
st.subheader("N-grams — frequências")
df_ngrams = compute_ngrams_counts(cleaned_docs, ngram_range=ngram_range, top_k=top_k)
st.dataframe(df_ngrams, use_container_width=True)

# Plot top ngrams
if not df_ngrams.empty:
    chart = alt.Chart(df_ngrams.reset_index()).mark_bar().encode(
        x=alt.X('count:Q'),
        y=alt.Y('term:N', sort='-x')
    ).properties(height=min(600, 25*len(df_ngrams)))
    st.altair_chart(chart, use_container_width=True)

# TF-IDF
st.subheader("TF-IDF — termos com maior importância média no corpus")
df_tfidf, tf_vectorizer, tfidf_matrix = compute_tfidf(cleaned_docs, ngram_range=tfidf_ngram, top_k=top_k)
st.dataframe(df_tfidf, use_container_width=True)

# Top TF-IDF por documento (opcional)
if st.checkbox("Mostrar top TF-IDF por documento (amostra)"):
    k = st.slider("Top K por documento", min_value=1, max_value=20, value=5)
    feature_names = np.array(tf_vectorizer.get_feature_names_out())
    rows = []
    for doc_i in range(min(10, tfidf_matrix.shape[0])):
        row = tfidf_matrix[doc_i].toarray().ravel()
        top_idx = row.argsort()[-k:][::-1]
        top_terms = [(feature_names[i], float(row[i])) for i in top_idx if row[i]>0]
        rows.append({"doc_index": doc_i, "top_terms": top_terms})
    st.write(rows)

# NOVELTY detection
st.subheader("Detecção de 'Novelty' (palavras fora do vocabulário histórico)")
df_docs_novel, df_top_new = novelty_detection(token_lists, historical_vocab, top_k=top_k)
st.markdown("Top tokens **novos** no corpus (fora do vocabulário histórico):")
st.dataframe(df_top_new, use_container_width=True)

# Per-document novelty sample
st.markdown("Amostra de novelty por documento (as primeiras 20 docs):")
if not df_docs_novel.empty:
    sample = df_docs_novel.head(20)[["doc_index","novelty_count","novelty_ratio","new_tokens"]]
    st.dataframe(sample, use_container_width=True)

# Permitir ao usuário adicionar novos tokens ao vocabulário e baixar atualizado
st.subheader("Atualizar/baixar vocabulário histórico")
to_add = st.multiselect("Escolha tokens novos para adicionar ao vocabulário (top novos)", options=df_top_new["token"].tolist(), default=[])
if st.button("Gerar arquivo de vocabulário atualizado"):
    new_vocab = sorted(set(list(historical_vocab) + list(to_add)))
    text_stream = "\n".join(new_vocab)
    st.success(f"Vocabulário atualizado com {len(to_add)} tokens adicionados. Total agora: {len(new_vocab)}")
    st.download_button("Download vocab_atualizado.txt", data=text_stream, file_name="vocab_atualizado.txt", mime="text/plain")

# Exemplos de tendência / evolução no tempo (se coluna de data válida)
if date_col is not None:
    st.subheader("Evolução temporal (se Data disponível)")
    df['parsed_date'] = pd.to_datetime(df[date_col], errors='coerce')
    if df['parsed_date'].notna().sum() == 0:
        st.info("Coluna de data não pôde ser convertida. Verifique formato (ex.: YYYY-MM-DD).")
    else:
        # agregação mensal
        df_temp = df.copy()
        df_temp['month'] = df_temp['parsed_date'].dt.to_period('M').dt.to_timestamp()
        # preparar contagem por termo selecionado
        st.markdown("Escolha termos (um ou mais) para ver a série temporal (contagem por mês).")
        possible_terms = df_ngrams['term'].tolist()[:200]
        selected_terms = st.multiselect("Termos para time series", options=possible_terms, default=possible_terms[:3])
        if selected_terms:
            # criar coluna text cleaned para busca por termo
            df_temp['cleaned'] = cleaned_docs
            # calcular contagem por mês por termo
            rows = []
            for t in selected_terms:
                g = df_temp[df_temp['cleaned'].str.contains(rf'\b{re.escape(t)}\b')].groupby('month').size().rename('count')
                tmp = g.reset_index()
                tmp['term'] = t
                rows.append(tmp)
            if rows:
                ts_df = pd.concat(rows, ignore_index=True).fillna(0)
                chart = alt.Chart(ts_df).mark_line(point=True).encode(
                    x='month:T',
                    y='count:Q',
                    color='term:N'
                ).interactive().properties(height=300)
                st.altair_chart(chart, use_container_width=True)
            else:
                st.info("Nenhuma ocorrência encontrada para os termos selecionados.")

# Download de outputs (freqs, tfidf, novelty)
st.subheader("Exportar resultados")
if st.button("Gerar arquivos CSV (ngram, tfidf, novelty)"):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as writer:
        df_ngrams.to_excel(writer, sheet_name="ngrams", index=False)
        df_tfidf.to_excel(writer, sheet_name="tfidf", index=False)
        df_top_new.to_excel(writer, sheet_name="novelty_top_tokens", index=False)
        # df_docs_novel pode ser grande; salvamos resumo
        df_docs_novel.to_excel(writer, sheet_name="novelty_per_doc", index=False)
    st.download_button("Download results.xlsx", data=buf.getvalue(), file_name="text_analysis_results.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

st.markdown("---")
st.subheader("Próximos passos recomendados (sugestões)")
st.write("""
- Para análise semântica mais avançada e detecção de tendências: usar embeddings (SciBERT / BioBERT / PubMedBERT ou sentence-transformers) e depois:
  - agrupar termos/abstracts por similaridade (clustering) para ver nichos emergentes;
  - medir aumento percentual de frequência de tokens/phrases por janela temporal (detecção de *bursts*);
  - usar outlier detection sobre vetores para achar documentos verdadeiramente “novos”.
- Para vocabulário histórico robusto: exporte um vocab a partir de todo seu histórico (tokens únicos por ano). Use esse vocab como baseline.
- Para dashboard contínuo: agende um job que atualize o vocabulário histórico mensalmente.
""")
