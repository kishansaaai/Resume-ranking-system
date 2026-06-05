"""
=============================================================
  RESUME SCREENER - Linear Algebra Final Project
=============================================================
  Linear Algebra Concepts Used:
  1. TF-IDF Vectorization     → Represents text as vectors in R^n
  2. Cosine Similarity        → Measures angle between two vectors
  3. Truncated SVD / LSA      → Low-rank matrix approximation, latent semantics
  4. PCA                      → Dimensionality reduction via eigenvectors
  5. Euclidean Distance       → L2 norm between vectors
  6. Matrix Operations        → Dot products, matrix-vector multiplication
=============================================================
"""

import os
import sys

# Ensure terminal outputs in UTF-8 to prevent Windows cp1252 encoding crashes
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import re
import json
import math
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import Counter


# ─────────────────────────────────────────────
# TEXT UTILITIES
# ─────────────────────────────────────────────

STOPWORDS = {
    "a","an","the","and","or","but","in","on","at","to","for","of","with",
    "by","from","as","is","was","are","were","be","been","being","have",
    "has","had","do","does","did","will","would","could","should","may",
    "might","this","that","these","those","i","my","we","our","you","your",
    "he","she","it","they","their","its","me","him","her","us","them",
    "not","no","so","up","out","if","then","than","about","into","over",
    "after","also","some","any","can","more","other","than","such","even",
    "through","only","both","each","most","between","during","including",
    "before","well","back","there","where","much","many","new","just"
}

def tokenize(text: str) -> list:
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    tokens = text.split()
    return [t for t in tokens if t not in STOPWORDS and len(t) > 2]


# ─────────────────────────────────────────────
# LINEAR ALGEBRA CONCEPT 1: TF-IDF
# ─────────────────────────────────────────────
# Each document becomes a vector in R^|vocabulary|
# TF(t,d)  = count(t in d) / total_terms(d)
# IDF(t)   = log(N / df(t))   where df = doc frequency
# TF-IDF   = TF * IDF

def compute_tfidf(documents: list) -> tuple:
    """
    Build the TF-IDF matrix.
    Returns: (matrix [n_docs x vocab_size], vocabulary list)
    
    LINEAR ALGEBRA: Each row is a document vector in high-dimensional space.
    The corpus forms an n_docs × vocab_size matrix A.
    """
    tokenized = [tokenize(doc) for doc in documents]
    
    # Build vocabulary
    vocab = sorted(set(t for tokens in tokenized for t in tokens))
    vocab_index = {w: i for i, w in enumerate(vocab)}
    N = len(documents)
    V = len(vocab)

    # Document frequency
    df = np.zeros(V)
    for tokens in tokenized:
        for w in set(tokens):
            if w in vocab_index:
                df[vocab_index[w]] += 1

    # IDF vector
    idf = np.log((N + 1) / (df + 1)) + 1   # smoothed

    # TF-IDF matrix
    matrix = np.zeros((N, V))
    for i, tokens in enumerate(tokenized):
        tf_counts = Counter(tokens)
        total = sum(tf_counts.values())
        for w, cnt in tf_counts.items():
            if w in vocab_index:
                j = vocab_index[w]
                tf = cnt / total
                matrix[i, j] = tf * idf[j]

    # L2-normalise each row (unit vectors)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1
    matrix = matrix / norms

    return matrix, vocab


# ─────────────────────────────────────────────
# LINEAR ALGEBRA CONCEPT 2: COSINE SIMILARITY
# ─────────────────────────────────────────────
# cos(θ) = (u · v) / (||u|| * ||v||)
# Since rows are already L2-normalised, this reduces to the dot product.

def cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
    """
    Cosine similarity between two vectors.
    = dot product for unit vectors.
    Range: [0, 1]  (1 = identical direction, 0 = orthogonal)
    """
    norm_u = np.linalg.norm(u)
    norm_v = np.linalg.norm(v)
    if norm_u == 0 or norm_v == 0:
        return 0.0
    return float(np.dot(u, v) / (norm_u * norm_v))


# ─────────────────────────────────────────────
# LINEAR ALGEBRA CONCEPT 3: TRUNCATED SVD (LSA)
# ─────────────────────────────────────────────
# A  =  U Σ V^T   (full SVD)
# Ak =  Uk Σk Vk^T  (rank-k approximation, best in Frobenius norm)
#
# Latent Semantic Analysis uses Ak to capture hidden topics.
# Documents are projected onto the k-dimensional semantic space.

def truncated_svd(matrix: np.ndarray, k: int = 20) -> tuple:
    """
    Compute the rank-k SVD of the TF-IDF matrix.
    Returns: (U_k, Sigma_k, Vt_k, doc_embeddings)
    
    doc_embeddings[i] = coordinates of doc i in the latent topic space.
    """
    k = min(k, min(matrix.shape) - 1)
    U, sigma, Vt = np.linalg.svd(matrix, full_matrices=False)
    
    U_k     = U[:, :k]
    sigma_k = sigma[:k]
    Vt_k    = Vt[:k, :]
    
    # Project documents into latent space: X_k = U_k * Sigma_k
    doc_embeddings = U_k * sigma_k   # (n_docs, k)
    
    return U_k, sigma_k, Vt_k, doc_embeddings


# ─────────────────────────────────────────────
# LINEAR ALGEBRA CONCEPT 4: PCA
# ─────────────────────────────────────────────
# 1. Centre data: X̃ = X - mean(X)
# 2. Covariance matrix: C = (1/n) X̃^T X̃
# 3. Eigendecomposition: C = Q Λ Q^T
# 4. Sort by eigenvalue; project onto top-k eigenvectors

def pca_2d(embeddings: np.ndarray) -> tuple:
    """
    Project doc embeddings to 2D via PCA for visualisation.
    Returns: (coords_2d, explained_variance_ratio)
    
    LINEAR ALGEBRA: eigenvectors of the covariance matrix are
    the principal directions of maximum variance.
    """
    X = embeddings - embeddings.mean(axis=0)
    C = (X.T @ X) / len(X)                        # covariance matrix
    eigenvalues, eigenvectors = np.linalg.eigh(C)  # C is symmetric → eigh
    
    # Sort descending
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues  = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    coords_2d = X @ eigenvectors[:, :2]            # project onto top-2 PCs
    explained  = eigenvalues[:2] / (eigenvalues.sum() + 1e-10)
    return coords_2d, explained


# ─────────────────────────────────────────────
# LINEAR ALGEBRA CONCEPT 5: EUCLIDEAN DISTANCE
# ─────────────────────────────────────────────
# d(u, v) = ||u - v||₂ = sqrt(Σ(u_i - v_i)²)

def euclidean_distance(u: np.ndarray, v: np.ndarray) -> float:
    return float(np.linalg.norm(u - v))


# ─────────────────────────────────────────────
# SCORING ENGINE
# ─────────────────────────────────────────────

def score_resume(resume_vec_raw:   np.ndarray,
                 resume_vec_lsa:   np.ndarray,
                 jd_vec_raw:       np.ndarray,
                 jd_vec_lsa:       np.ndarray,
                 weights: dict = None) -> dict:
    """
    Combine multiple LA-based similarity signals into a final score.
    
    Signals
    -------
    cosine_raw : cosine similarity in original TF-IDF space
    cosine_lsa : cosine similarity in LSA latent space
    l2_lsa     : inverse Euclidean distance in LSA space (normalised)
    
    Final score = weighted average of the three signals.
    """
    if weights is None:
        weights = {"cosine_raw": 0.40, "cosine_lsa": 0.45, "l2_lsa": 0.15}

    cos_raw = cosine_similarity(resume_vec_raw, jd_vec_raw)
    cos_lsa = cosine_similarity(resume_vec_lsa, jd_vec_lsa)
    
    dist_lsa = euclidean_distance(resume_vec_lsa, jd_vec_lsa)
    l2_score = 1.0 / (1.0 + dist_lsa)   # maps distance → [0,1]

    final = (weights["cosine_raw"] * cos_raw
           + weights["cosine_lsa"] * cos_lsa
           + weights["l2_lsa"]     * l2_score)

    return {
        "cosine_tfidf": round(cos_raw,   4),
        "cosine_lsa":   round(cos_lsa,   4),
        "l2_score":     round(l2_score,  4),
        "final_score":  round(final,     4),
        "percentage":   round(final * 100, 2)
    }


# ─────────────────────────────────────────────
# KEYWORD GAP ANALYSIS
# ─────────────────────────────────────────────

def keyword_gap(resume_text: str, jd_text: str, top_n: int = 10) -> dict:
    """Find important JD keywords missing from / present in the resume."""
    jd_tokens     = set(tokenize(jd_text))
    resume_tokens = set(tokenize(resume_text))

    present = sorted(jd_tokens & resume_tokens)
    missing = sorted(jd_tokens - resume_tokens)

    return {
        "keywords_matched": present[:top_n],
        "keywords_missing": missing[:top_n],
        "match_ratio":      round(len(present) / max(len(jd_tokens), 1), 4)
    }


# ─────────────────────────────────────────────
# SINGULAR VALUE ANALYSIS (bonus LA insight)
# ─────────────────────────────────────────────

def singular_value_info(sigma: np.ndarray) -> dict:
    """
    Analyse singular values.
    The ratio  σ₁² / Σσᵢ²  is the fraction of variance captured
    by the first singular vector — same idea as PCA explained variance.
    """
    energy      = sigma ** 2
    total       = energy.sum()
    cumulative  = np.cumsum(energy) / total
    k90         = int(np.searchsorted(cumulative, 0.90)) + 1
    return {
        "top5_singular_values":   [round(s, 4) for s in sigma[:5].tolist()],
        "variance_top_component": round(float(energy[0] / total), 4),
        "components_for_90pct":   k90
    }


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

def run_screener(resume_dir: str, jd_text: str, output_dir: str = "results",
                 top_k_svd: int = 20) -> list:
    """
    Full pipeline:
    1. Load resumes
    2. Build TF-IDF matrix  (Linear Algebra: vectors in R^V)
    3. Truncated SVD / LSA  (Linear Algebra: low-rank approximation)
    4. Score each resume     (Linear Algebra: cosine sim + L2 norm)
    5. PCA for 2-D view      (Linear Algebra: eigendecomposition)
    6. Save JSON results
    """
    print("=" * 60)
    print("  RESUME SCREENER  —  Linear Algebra Final Project")
    print("=" * 60)

    # ── Load resumes ──────────────────────────────────────────
    resume_files = sorted(list(Path(resume_dir).glob("*.txt")) + list(Path(resume_dir).glob("*.pdf")))
    if not resume_files:
        print(f"[!] No resumes (.txt or .pdf) found in '{resume_dir}'")
        return []

    resume_texts = []
    resume_names = []
    for f in resume_files:
        if f.suffix.lower() == ".pdf":
            try:
                import PyPDF2
                with open(f, "rb") as pdf_file:
                    reader = PyPDF2.PdfReader(pdf_file)
                    text = ""
                    for page in reader.pages:
                        t = page.extract_text()
                        if t:
                            text += t + "\n"
                resume_texts.append(text)
            except Exception as e:
                print(f"[!] Error reading PDF '{f.name}': {e}")
                resume_texts.append("")
        else:
            resume_texts.append(f.read_text(encoding="utf-8"))
        resume_names.append(f.stem.replace("_", " ").title())
    
    print(f"\n[+] Loaded {len(resume_texts)} resumes")

    # ── Build TF-IDF corpus (JD included as last document) ────
    corpus      = resume_texts + [jd_text]
    tfidf_matrix, vocab = compute_tfidf(corpus)

    n_docs   = len(resume_texts)
    jd_idx   = n_docs                     # last row = JD
    R_raw    = tfidf_matrix[:n_docs]      # resume rows
    jd_raw   = tfidf_matrix[jd_idx]       # JD row

    print(f"[+] TF-IDF matrix shape : {tfidf_matrix.shape}  "
          f"(documents × vocabulary)")

    # ── Truncated SVD / LSA ───────────────────────────────────
    _, sigma, _, embeddings = truncated_svd(tfidf_matrix, k=top_k_svd)
    R_lsa = embeddings[:n_docs]
    jd_lsa = embeddings[jd_idx]

    sv_info = singular_value_info(sigma)
    print(f"[+] SVD k={top_k_svd}  "
          f"| Top singular value explains "
          f"{sv_info['variance_top_component']*100:.1f}% of variance")
    print(f"    Components needed for 90% variance: "
          f"{sv_info['components_for_90pct']}")

    # ── PCA to 2D for report ───────────────────────────────────
    all_lsa      = np.vstack([R_lsa, jd_lsa])
    coords_2d, explained = pca_2d(all_lsa)
    print(f"[+] PCA 2-D explains {sum(explained)*100:.1f}% of LSA variance")

    # ── Score each resume ─────────────────────────────────────
    results = []
    for i, name in enumerate(resume_names):
        scores  = score_resume(R_raw[i], R_lsa[i], jd_raw, jd_lsa)
        gap     = keyword_gap(resume_texts[i], jd_text)
        pca_xy  = [round(float(coords_2d[i, 0]), 4),
                   round(float(coords_2d[i, 1]), 4)]
        jd_xy   = [round(float(coords_2d[n_docs, 0]), 4),
                   round(float(coords_2d[n_docs, 1]), 4)]

        results.append({
            "rank":              0,        # filled after sort
            "candidate":         name,
            "file":              str(resume_files[i].name),
            **scores,
            **gap,
            "pca_coordinates":   pca_xy,
            "jd_pca_coordinates": jd_xy,
        })

    # Sort by final score descending and assign ranks
    results.sort(key=lambda x: x["final_score"], reverse=True)
    for rank, r in enumerate(results, 1):
        r["rank"] = rank

    # ── Print summary ─────────────────────────────────────────
    print("\n" + "─" * 60)
    print(f"  {'RANK':<6} {'CANDIDATE':<22} {'SCORE':>7}  {'COSINE-RAW':>10}  {'COSINE-LSA':>10}")
    print("─" * 60)
    for r in results:
        bar = "█" * int(r["percentage"] / 5)
        print(f"  #{r['rank']:<5} {r['candidate']:<22} {r['percentage']:>6.1f}%  "
              f"{r['cosine_tfidf']:>10.4f}  {r['cosine_lsa']:>10.4f}  {bar}")
    print("─" * 60)

    # ── Save JSON output ──────────────────────────────────────
    os.makedirs(output_dir, exist_ok=True)
    ts        = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path  = os.path.join(output_dir, f"screening_results_{ts}.json")

    payload = {
        "run_timestamp": ts,
        "total_resumes": n_docs,
        "tfidf_vocab_size": len(vocab),
        "svd_components": top_k_svd,
        "singular_value_analysis": sv_info,
        "pca_explained_variance_2d": [round(float(e), 4) for e in explained],
        "rankings": results
    }

    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\n[✓] Results saved → {out_path}")
    return results


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # ── Job Description (edit as needed) ─────────────────────
    JOB_DESCRIPTION = """
    We are hiring a Data Analyst with strong skills in Python, SQL, and Machine Learning.

    Responsibilities:
    Analyze large datasets using Python and SQL.
    Build predictive models using machine learning algorithms.
    Perform data cleaning and preprocessing.
    Generate reports and data visualizations.

    Requirements:
    Proficiency in Python Pandas NumPy.
    Experience with SQL and database management.
    Knowledge of machine learning and data science concepts.
    Strong analytical and problem-solving skills.

    Preferred Qualifications:
    Experience with data visualization tools Tableau Power BI Matplotlib.
    Knowledge of statistics and linear algebra.
    """

    # ── Configuration ─────────────────────────────────────────
    RESUME_DIR  = "resumes"    # folder containing .txt resume files
    OUTPUT_DIR  = "results"    # where JSON results are saved
    SVD_COMPONENTS = 20        # number of latent dimensions for LSA

    # ── Run ───────────────────────────────────────────────────
    rankings = run_screener(
        resume_dir  = RESUME_DIR,
        jd_text     = JOB_DESCRIPTION,
        output_dir  = OUTPUT_DIR,
        top_k_svd   = SVD_COMPONENTS,
    )

    if rankings:
        print(f"\n🏆  Top candidate: {rankings[0]['candidate']}  "
              f"({rankings[0]['percentage']}%)")
