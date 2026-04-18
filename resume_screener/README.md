# Resume Screener — Linear Algebra Final Project
## CSE Linear Algebra Course

---

## What This Project Does

This tool ranks job applicant resumes against a job description using **pure Linear Algebra** — no ML frameworks required. Every scoring step is grounded in a concrete LA concept.

---

## Linear Algebra Concepts Used

| # | Concept | Where Used |
|---|---------|-----------|
| 1 | **TF-IDF Vectorization** | Each document → vector in ℝⁿ (n = vocab size) |
| 2 | **Cosine Similarity** | cos(θ) = u·v / (‖u‖‖v‖) measures angle between resume & JD vectors |
| 3 | **Truncated SVD / LSA** | A ≈ UₖΣₖVₖᵀ — low-rank approximation for latent topic space |
| 4 | **PCA (Eigendecomposition)** | C = QΛQᵀ — projects docs to 2D for visualization |
| 5 | **L2 Euclidean Distance** | ‖u−v‖₂ — absolute distance in latent space |
| 6 | **Matrix–Vector Product** | Document embeddings X_k = Uₖ × diag(Σₖ) |

---

## Project Structure

```
resume_screener/
├── screener.py          ← Main pipeline (all LA math here)
├── generate_report.py   ← HTML report generator
├── resumes/             ← Put .txt resume files here
│   ├── alice_chen.txt
│   ├── bob_martinez.txt
│   ├── priya_sharma.txt
│   ├── james_obrien.txt
│   └── neha_krishnan.txt
└── results/             ← Auto-created output folder
    ├── screening_results_<timestamp>.json
    └── report.html
```

---

## How to Run

### Requirements
- Python 3.8+
- NumPy (`pip install numpy`)

That's it — no sklearn, no NLTK, no pandas needed.

### Step 1 — Install dependency
```bash
pip install numpy
```

### Step 2 — Add your resumes
Drop plain `.txt` resume files into the `resumes/` folder.
(5 sample resumes are already included for demo.)

### Step 3 — Edit the Job Description (optional)
Open `screener.py` and scroll to the bottom. Edit the `JOB_DESCRIPTION` string to match your hiring needs.

### Step 4 — Run the screener
```bash
python screener.py
```
You'll see a ranked table printed in the terminal.

### Step 5 — Generate the HTML report
```bash
python generate_report.py
```
Open `results/report.html` in any browser for the full visual report with:
- Ranked bar chart with scores
- PCA 2-D scatter plot (document space)
- Singular Value chart
- Keyword gap analysis per candidate

---

## Scoring Formula

```
Final Score = 0.40 × CosineSimilarity(TF-IDF space)
            + 0.45 × CosineSimilarity(LSA latent space)
            + 0.15 × L2Score(LSA space)

where L2Score(u,v) = 1 / (1 + ‖u−v‖₂)
```

---

## Scalability

The pipeline is fully vectorised with NumPy. To screen hundreds of resumes:
- All resumes are processed in one matrix operation
- SVD via `numpy.linalg.svd` (efficient for up to ~10K docs)
- For very large corpora (>10K), swap `np.linalg.svd` for `scipy.sparse.linalg.svds`

---

## Outputs

**JSON** (`results/screening_results_<timestamp>.json`)
- Full scores, keyword analysis, PCA coordinates, SVD metrics

**HTML** (`results/report.html`)
- Visual dashboard with all charts — open in browser, no server needed

---

## Author Notes

This project demonstrates that classical Linear Algebra — not deep learning — is sufficient to build a meaningful text similarity engine. The math of SVD and eigendecomposition underpins modern NLP (BERT uses attention, which is matrix multiplication; word embeddings are decomposed co-occurrence matrices).
