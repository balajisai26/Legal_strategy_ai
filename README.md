# Legal Strategy AI — Graph-RAG & Machine Learning Verdict Prediction

An advanced, production-grade legal research and strategy recommendation assistant for Indian Supreme Court precedents. The system integrates a **Graph-RAG precedent retriever** using a SentenceTransformer and FAISS vector database with a **Machine Learning verdict predictor pipeline** using a Random Forest classifier.

---

## 🛠️ Summary of Recent Upgrades & Architectural Enhancements

We have re-engineered and expanded the system to support a robust temporal dataset, offline ML prediction of justice, and custom premium frontends:

### 1. 40-Year Kaggle PDF Judgments Integration
*   **Temporal Sampling:** Programmatically parsed and integrated exactly **80 real Indian Supreme Court judgments** spanning **40 years (from 1985 to 2024)**, extracting exactly 2 cases per year to form a balanced temporal split.
*   **PDF Feature Extractor:** Created `scripts/process_kaggle_pdfs.py` to stream, unzip, and extract:
    *   **Facts:** The introduction of the case (first 4,000 characters).
    *   **Held/Judgment:** The remaining text.
    *   **Target Outcome:** Classified programmatically using regex and keyword search into **Acquittal / Win** (`1`) or **Conviction / Loss** (`0`).
*   **Database Expansion:** Merged all extracted records into the master dataset `data/raw/indian_legal_dataset.json`, expanding the database to **137 precedents**.
*   **Vector Store Reindexing:** Rebuilt FAISS SentenceTransformer (`all-MiniLM-L6-v2`) embeddings for all 137 precedents.

### 2. Machine Learning Verdict Predictor Pipeline
*   **Text Preprocessing:** Lowercases text, strips punctuation, removes NLTK English stopwords, and performs NLTK WordNet lemmatization on case facts.
*   **Vectorization & Encoding:** Fits a `CountVectorizer(ngram_range=(1,2), max_features=3000)` on the cleaned facts and a `OneHotEncoder` on categorical fields (`case_type` and `court`).
*   **Classification Model:** Trains a `RandomForestClassifier` with 150 estimators and balanced class weights to predict the probability of acquittal/appellant win.
*   **Serialization:** Saves the pipeline to `backend/core/verdict_predictor.pkl` (reaches ~61% accuracy on out-of-sample temporal splits and is re-fitted on the entire 137 cases for production use).

### 3. FastAPI `/predict-verdict` API Endpoint
*   **Lifespan Model Loader:** Automatically loads the pickled Random Forest pipeline at server startup.
*   **Pydantic Schema Validation:** Uses `VerdictPredictionRequest` and `VerdictPredictionResponse` to validate inputs and outputs (including `probability_win`, `outcome_prediction`, and `confidence_class`).
*   **Self-Testing:** Includes automated coverage in our testing suite to prevent missing-model exceptions.

### 4. Plotly Speedometer Gauge & Dark Mode Bug Resolution
*   **Plotly ValueError Fix:** Resolved a frontend crash caused by Plotly's `go.Indicator` gauge bar properties. We changed the invalid `'width'` attribute under `'bar'` to the valid `'thickness': 0.25` key.
*   **High-Contrast Dark Mode Styling:** Fixed text visibility bugs where browser dark-mode settings caused white text to render on light containers. Added explicit high-contrast text color overrides to `.precedent-card`, `.disclaimer`, and `.recommendation-box` CSS wrappers inside `frontend/streamlit_app.py`.

---

## 📐 System Architecture

The following block diagram represents the hybrid execution flow of the Graph-RAG retrieval and ML prediction systems:

```mermaid
graph TD
    UserQuery[User Case facts & Metadata] --> API[FastAPI Gateway]
    
    %% RAG Pathway
    API --> Embedder[SentenceTransformers Embedder]
    Embedder --> FAISS[FAISS Vector Search]
    FAISS --> HybridSearch[Hybrid Graph-RAG Search]
    HybridSearch --> PrecedentDB[(137 Case Precedent Pool)]
    PrecedentDB --> RecCard[Actionable Top-1 Strategy Card]
    
    %% ML Pathway
    API --> Preprocessor[NLTK Preprocessing & Lemmatizer]
    Preprocessor --> NLPVectorizer[NLP CountVectorizer]
    NLPVectorizer --> RFClassifier[Random Forest Classifier]
    RFClassifier --> Speedometer[Plotly Gauge Victory Probability]
    
    %% Output
    RecCard --> Streamlit[Streamlit UI Dashboard]
    Speedometer --> Streamlit
```

---

## 🚀 Execution & Deployment Commands

Ensure you are in the root directory:
```bash
cd /Users/saibalaji/Downloads/legal_strategy_ai
```

### 1. Re-train & Re-index (Maintenance Commands)

If you modify the case dataset or add more judgements, run these to update the system:

*   **Re-train the Verdict Predictor Model:**
    ```bash
    venv/bin/python scripts/train_verdict_predictor.py
    ```
*   **Rebuild the FAISS Vector Database:**
    ```bash
    venv/bin/python scripts/setup_system.py
    ```

---

### 2. Local App Execution (Python Virtual Environment)

Open **two separate Terminal windows or tabs** and execute the commands below:

#### Terminal Tab 1: Start the Backend REST API
```bash
cd /Users/saibalaji/Downloads/legal_strategy_ai
venv/bin/python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```
*   **FastAPI URL:** [http://localhost:8000](http://localhost:8000)
*   **Swagger API Docs:** [http://localhost:8000/docs](http://localhost:8000/docs)

#### Terminal Tab 2: Start the Streamlit Web Application
```bash
cd /Users/saibalaji/Downloads/legal_strategy_ai
venv/bin/streamlit run frontend/streamlit_app.py --server.port 8501
```
*   **Streamlit Web App:** [http://localhost:8501](http://localhost:8501)

---

### 3. Full-Stack Docker Deployment

Build, run, and manage the Neo4j Graph, FastAPI, and Streamlit stack containerized:

*   **Start All Services (Logs visible):**
    ```bash
    docker-compose up --build
    ```
*   **Start in the Background (Daemon Mode):**
    ```bash
    docker-compose up -d --build
    ```
*   **Stop and Shutdown All Containers:**
    ```bash
    docker-compose down
    ```
*   **Full Database Purge and Reset:**
    ```bash
    docker-compose down -v
    ```

| Docker Service | Local Address | Auth / Credentials |
| :--- | :--- | :--- |
| **Streamlit Dashboard** | [http://localhost:8501](http://localhost:8501) | None |
| **FastAPI Swagger API** | [http://localhost:8000/docs](http://localhost:8000/docs) | None |
| **Neo4j DB Console** | [http://localhost:7474](http://localhost:7474) | `neo4j` / `legalai2024` |

---

### 4. Running the Test Suite

Validate all parser utilities, FAISS embeddings, and endpoints:

```bash
venv/bin/pytest tests/test_suite.py
```
*(Runs 47 tests across all modules successfully.)*





