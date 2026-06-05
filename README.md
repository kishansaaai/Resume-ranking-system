# 🚀 Resume Ranking & Screening System

An intelligent candidate resume screening system that ranks applicant profiles against job descriptions using term-frequency matching algorithms. It offers two interfaces:

1. **💻 Interactive Web App (`index.html`)**: A zero-dependency, pure HTML/CSS/JS client-side web application. Drag-and-drop PDF/TXT resumes to instantly get match scores, missing keyword alerts, and highlights.
2. **🐍 Python CLI Screener (`resume_screener/`)**: A pure Linear Algebra pipeline powered by NumPy. Computes TF-IDF matrices, Latent Semantic Analysis (Truncated SVD), and PCA dimensions to rank resumes.

---

## 🎨 Interactive Web App Dashboard

The web interface is self-contained in a single file and runs completely in the browser — no installation, framework, or backend required.

### Features
* **PDF & Text Extraction**: Parses `.pdf` files on-the-fly directly in the browser using a client-side PDF.js worker.
* **TF-IDF & Keywords Matcher**: Normalizes text inputs, filters English stopwords, weights Job Description terms by frequency, and measures resume keyword coverage.
* **Match Score radial Dial**: Renders an animated SVG progress ring that changes color based on alignment grade.
* **Keyword Gap Analytics**: Displays matched keywords (green chips) and missing requirements (red chips).
* **Highlighted Resume View**: Highlights all matching keywords within the parsed resume preview pane.
* **Actionable Advice**: Dynamically writes suggestions to optimize the resume based on missing terms.

### How to Run the Web App
1. Open the **[`index.html`](index.html)** file in any web browser (Double-click `index.html` or drag it into Chrome/Firefox).
2. Paste the Job Description and drop/paste a resume to begin analysis!

---

## 💻 Python CLI Screener (Linear Algebra Project)

Located in the **[`resume_screener/`](resume_screener/)** folder. It applies raw mathematical concepts to score similarities.

### Linear Algebra Concepts Used

* **TF-IDF Vectorization**: Represents document vectors in a high-dimensional vocabulary space $\mathbb{R}^V$.
* **Cosine Similarity**: Measures the cosine of the angle between doc and JD vectors.
* **Truncated SVD (LSA)**: Best rank-$k$ low-rank matrix approximation (Frobenius norm) to represent documents in latent topic spaces.
* **PCA (Eigendecomposition)**: Computes the eigenvectors of the covariance matrix to project LSA coordinates onto a 2D plane.
* **Euclidean Distance ($L_2$ norm)**: Measures absolute distance in topic space, mapping it to similarity.

### How to Run the CLI Screener
1. Navigate to the folder:
   ```bash
   cd resume_screener
   ```
2. Install NumPy:
   ```bash
   pip install numpy
   ```
3. Place `.txt` or `.pdf` resumes into the `resumes/` folder.
4. Run the script:
   ```bash
   python screener.py
   ```
5. Build the HTML report:
   ```bash
   python generate_report.py
   ```
   Open `results/report.html` to view the 2D PCA document space charts.
