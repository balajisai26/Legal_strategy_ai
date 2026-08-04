"""
streamlit_app.py — Legal Strategy AI Dashboard
================================================
Production Streamlit frontend for the Legal Strategy
Recommendation System.

PAGES:
  1. Case Analysis    — Submit a case, get top-1 recommendation
  2. Semantic Search  — Search similar precedents by text
  3. Citation Search  — Extract and validate legal citations
  4. Graph Explorer   — Interactive citation graph visualization
  5. Dataset Browser  — Browse the Indian legal judgment dataset
  6. System Health    — Monitor backend component status

FEATURES:
  - Live connection to FastAPI backend
  - Interactive pyvis citation graph
  - IPC section analysis display
  - Confidence score gauge
  - Precedent case cards
  - Disclaimer and educational purpose notice
"""

import streamlit as st
import requests
import json
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from pyvis.network import Network
import tempfile
import os
from pathlib import Path

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Legal Strategy AI",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Styles
# ─────────────────────────────────────────────

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a237e 0%, #283593 50%, #1565c0 100%);
        padding: 2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .recommendation-box {
        background: linear-gradient(135deg, #e8f5e9 0%, #f1f8e9 100%);
        border-left: 6px solid #2e7d32;
        padding: 1.5rem;
        border-radius: 8px;
        margin: 1rem 0;
        color: #064e3b;
    }
    .precedent-card {
        background: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
        color: #1e293b;
    }
    .confidence-high { color: #2e7d32; font-weight: bold; font-size: 1.2rem; }
    .confidence-med  { color: #f57f17; font-weight: bold; font-size: 1.2rem; }
    .confidence-low  { color: #c62828; font-weight: bold; font-size: 1.2rem; }
    .disclaimer {
        background: #fff3e0;
        border: 1px solid #ff8f00;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
        font-size: 0.9rem;
        color: #7c2d12;
    }
    .ipc-badge {
        display: inline-block;
        background: #1565c0;
        color: white;
        padding: 2px 10px;
        border-radius: 12px;
        margin: 2px;
        font-size: 0.85rem;
    }
    .metric-card {
        background: white;
        border-radius: 8px;
        padding: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
        color: #1e293b;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# API Helpers
# ─────────────────────────────────────────────

def api_get(endpoint: str, params: dict = None):
    try:
        resp = requests.get(f"{API_BASE}{endpoint}", params=params, timeout=30)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to API. Ensure FastAPI backend is running on port 8000.")
        return None
    except Exception as e:
        st.error(f"API error: {e}")
        return None


def api_post(endpoint: str, payload: dict):
    try:
        resp = requests.post(f"{API_BASE}{endpoint}", json=payload, timeout=60)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to API. Ensure FastAPI backend is running on port 8000.")
        return None
    except Exception as e:
        st.error(f"API error: {e}")
        return None


# ─────────────────────────────────────────────
# Sidebar Navigation
# ─────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚖️ Legal Strategy AI")
    st.markdown("*Graph-RAG Legal Research System*")
    st.markdown("---")

    page = st.radio(
        "Navigate",
        [
            "🏛️ Case Analysis",
            "🔍 Semantic Search",
            "📄 Citation Search",
            "🕸️ Graph Explorer",
            "📚 Dataset Browser",
            "💡 System Health",
        ],
    )

    st.markdown("---")
    st.markdown("### ⚙️ Pipeline Controls")
    similarity_threshold = st.slider(
        "Similarity Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.30,
        step=0.05,
        help="Adjust the strictness of semantic vector search filtering. Lower values are more permissive, showing more matches."
    )
    st.markdown("""
    **Tech Stack**
    - FastAPI + Neo4j
    - Sentence Transformers
    - FAISS Vector Search
    - Graph-RAG Pipeline
    - spaCy + LangChain
    """)

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.75rem; color:#666;'>
    ⚠️ Educational purposes only.<br>
    Not legal advice. Indian Legal Dataset.
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>⚖️ Legal Strategy Recommendation System</h1>
    <p>Graph-RAG · Citation Intelligence · Semantic Precedent Retrieval · Indian Legal AI</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# PAGE 1: Case Analysis
# ─────────────────────────────────────────────

if page == "🏛️ Case Analysis":
    st.header("Case Analysis & Strategy Recommendation")
    st.markdown("""
    Submit your case details below. The system will analyze the facts, retrieve similar precedents 
    from the Indian legal judgment database, traverse the citation graph, and recommend **one best legal strategy**.
    """)

    st.markdown('<div class="disclaimer">⚠️ <strong>Disclaimer:</strong> This tool is strictly for educational legal-tech research and precedent analysis. It does not constitute legal advice. Always consult a qualified advocate for professional legal guidance.</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])

    with col1:
        case_description = st.text_area(
            "Case Facts & Description *",
            placeholder=(
                "Describe the case in detail. Include: charges, facts, evidence available, "
                "witness situation, any prior judgments mentioned, and the accused's background.\n\n"
                "Example: My client is accused of theft under IPC 379. "
                "The prosecution's only evidence is one witness who saw the accused near the scene. "
                "No stolen property was recovered. The accused has no prior criminal record."
            ),
            height=180,
        )
        additional_context = st.text_area(
            "Additional Context (optional)",
            placeholder="Court name, judge, any specific procedural issues...",
            height=80,
        )

    with col2:
        case_type = st.selectbox(
            "Case Type",
            ["theft", "murder", "cheating_fraud", "domestic_violence",
             "narcotics", "robbery", "commercial_dispute", "family_matrimonial",
             "cyber_crime", "other"],
        )
        evidence_strength = st.select_slider(
            "Evidence Strength",
            options=["weak", "moderate", "strong"],
            value="moderate",
        )
        ipc_input = st.text_input(
            "IPC Sections (comma separated)",
            placeholder="e.g. 379, 411, 34",
        )
        court = st.text_input("Court (optional)", placeholder="Bombay High Court")

    ipc_sections = [s.strip() for s in ipc_input.split(",") if s.strip()] if ipc_input else []

    col_btn, col_clear = st.columns([1, 4])
    with col_btn:
        analyze_btn = st.button("🔍 Analyze Case", type="primary", use_container_width=True)

    if analyze_btn:
        if not case_description or len(case_description) < 20:
            st.error("Please provide a case description of at least 20 characters.")
        else:
            with st.spinner("Analyzing case... Running Graph-RAG pipeline & ML Verdict Predictor..."):
                payload = {
                    "case_description": case_description,
                    "case_type": case_type,
                    "evidence_strength": evidence_strength,
                    "ipc_sections": ipc_sections,
                    "additional_context": additional_context or None,
                    "court": court or None,
                    "similarity_threshold": similarity_threshold,
                }
                result = api_post("/recommend", payload)
                
                # Call verdict predictor
                pred_payload = {
                    "case_description": case_description,
                    "case_type": case_type,
                    "court": court or "Supreme Court of India",
                    "year": 2024
                }
                pred_result = api_post("/predict-verdict", pred_payload)

            if result:
                st.success("✅ Analysis complete!")
                st.markdown("---")

                # Check for fallback recommendation
                is_fallback = result["top_precedent"]["case_id"] == "N/A"
                if is_fallback:
                    st.warning("⚠️ **No direct precedents found matching your criteria at the current threshold level.** A fallback recommendation has been generated using general legal rules. Try **lowering the Similarity Threshold** in the sidebar to retrieve broader matches.")

                # ── Recommendation and Verdict Gauge Layout ──
                col_rec, col_gauge = st.columns([1.3, 1.0])
                
                with col_rec:
                    st.subheader("⚡ Top-1 Legal Strategy Recommendation")
                    st.markdown(f"""
                    <div class="recommendation-box" style="height: 250px; overflow-y: auto; padding: 1.2rem; border-radius: 10px; background-color: #e8f5e9; border: 1px solid #c8e6c9;">
                        <h3 style="color:#1b5e20; margin:0; font-size:1.15rem;">📋 Recommended Strategy</h3>
                        <p style="font-size:1.05rem; margin-top:0.6rem; line-height: 1.5; color: #2e7d32;">{result['recommendation']}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                with col_gauge:
                    st.subheader("🔮 ML Outcome & Victory Prediction")
                    if pred_result:
                        prob_pct = pred_result["probability_win"] * 100
                        pred_outcome = pred_result["outcome_prediction"]
                        conf_class = pred_result["confidence_class"]
                        
                        # Set color base on class
                        if "High Victory" in conf_class:
                            text_color = "#2e7d32" # Green
                        elif "Moderate" in conf_class:
                            text_color = "#e65100" # Orange
                        else:
                            text_color = "#c62828" # Red
                            
                        # Render premium indicator gauge
                        fig = go.Figure(go.Indicator(
                            mode="gauge+number",
                            value=prob_pct,
                            domain={'x': [0, 1], 'y': [0, 1]},
                            number={'suffix': "%", 'font': {'size': 26, 'color': '#0d47a1', 'family': 'Inter'}},
                            title={'text': f"<span style='font-size:1.05rem;font-weight:bold;color:{text_color};'>{conf_class}</span><br><span style='font-size:0.85rem;color:#616161;'>Predicted: {pred_outcome}</span>", 'font': {'size': 14}},
                            gauge={
                                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#424242"},
                                'bar': {'color': "#1976d2", 'thickness': 0.25},
                                'bgcolor': "white",
                                'borderwidth': 1,
                                'bordercolor': "#e0e0e0",
                                'steps': [
                                    {'range': [0, 33], 'color': '#ffebee'},  # Soft Red
                                    {'range': [33, 66], 'color': '#fff8e1'},  # Soft Yellow
                                    {'range': [66, 100], 'color': '#e8f5e9'}  # Soft Green
                                ]
                            }
                        ))
                        fig.update_layout(
                            height=200,
                            margin=dict(l=10, r=10, t=20, b=10),
                            paper_bgcolor="rgba(0,0,0,0)",
                            font={'family': "Inter, system-ui"}
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("Verdict prediction model is initializing or unavailable.")

                st.markdown("<br>", unsafe_allow_html=True)

                # ── Confidence + Metrics Row ──
                m1, m2, m3, m4 = st.columns(4)
                conf = result["confidence_score"]
                conf_color = "confidence-high" if conf >= 0.7 else ("confidence-med" if conf >= 0.5 else "confidence-low")
                m1.markdown(f"**Confidence**\n\n<span class='{conf_color}'>{conf*100:.1f}%</span>", unsafe_allow_html=True)
                m2.metric("Top Precedent", result["top_precedent"]["case_id"])
                m3.metric("Precedent Court", result["top_precedent"]["court"][:20])
                m4.metric("Precedent Outcome", result["top_precedent"]["outcome"])

                # ── Reasoning ──
                with st.expander("📖 Reasoning & Explanation", expanded=True):
                    st.markdown(result["reasoning"])

                # ── Top Precedent ──
                st.subheader("🏛️ Primary Precedent")
                prec = result["top_precedent"]
                st.markdown(f"""
                <div class="precedent-card">
                    <strong>{prec['case_name']}</strong> ({prec['court']}, {prec['year']})<br>
                    <em>Outcome:</em> {prec['outcome']} | <em>Evidence:</em> {prec['evidence_strength']}<br>
                    <em>Similarity:</em> {prec['similarity_score']:.1%}<br>
                    <em>Strategy:</em> {prec['strategy']}
                </div>
                """, unsafe_allow_html=True)

                # ── Supporting Cases ──
                if result.get("supporting_cases"):
                    st.subheader("📌 Supporting Precedents")
                    for supp in result["supporting_cases"]:
                        st.markdown(f"""
                        <div class="precedent-card">
                            <strong>{supp['case_name']}</strong> ({supp['court']}, {supp['year']}) — {supp['outcome']}
                            | Similarity: {supp['similarity_score']:.1%}
                        </div>
                        """, unsafe_allow_html=True)

                # ── IPC Analysis ──
                if result.get("ipc_analysis"):
                    st.subheader("📜 IPC Section Analysis")
                    for sec, analysis in result["ipc_analysis"].items():
                        with st.expander(f"IPC / {sec}"):
                            st.markdown(analysis)

                # ── Key Citations ──
                if result.get("key_citations"):
                    st.subheader("🔗 Key Citations")
                    for cit in result["key_citations"]:
                        st.markdown(f"- `{cit['raw_text']}` — Relevance: {cit.get('relevance_score', 0):.0%}")

                # ── Disclaimer ──
                st.markdown(f'<div class="disclaimer">{result["disclaimer"]}</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────
# PAGE 2: Semantic Search
# ─────────────────────────────────────────────

elif page == "🔍 Semantic Search":
    st.header("Semantic Case Search")
    st.markdown("Search for similar legal cases using natural language. Results ranked by semantic similarity.")

    query = st.text_input(
        "Search Query",
        placeholder="e.g. theft with no recovery evidence and single witness testimony",
    )
    top_k = st.slider("Number of results", 1, 20, 5)

    if st.button("🔍 Search", type="primary"):
        if query:
            with st.spinner("Searching..."):
                result = api_get("/search/semantic", params={"query": query, "top_k": top_k, "threshold": similarity_threshold})

            if result and result.get("results"):
                st.success(f"Found {result['count']} similar cases")
                df = pd.DataFrame(result["results"])
                if "similarity_score" in df.columns:
                    df = df.sort_values("similarity_score", ascending=False)
                    df["similarity_score"] = df["similarity_score"].round(4)
                st.dataframe(df, use_container_width=True)

                # Similarity bar chart
                if len(df) > 0:
                    fig = px.bar(
                        df.head(10),
                        x="case_id",
                        y="similarity_score",
                        color="outcome",
                        title="Semantic Similarity Scores",
                        labels={"similarity_score": "Cosine Similarity", "case_id": "Case ID"},
                    )
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.markdown("""
                <div style="background-color: #fff3e0; border-left: 6px solid #ff9800; padding: 1.5rem; border-radius: 8px; margin: 1rem 0;">
                    <h4 style="color: #e65100; margin: 0 0 0.5rem 0;">🔍 No Similar Precedents Found</h4>
                    <p style="margin: 0; font-size: 1rem; color: #5d4037; line-height: 1.5;">
                        We couldn't find any Indian legal cases in the database matching your search query at the current similarity threshold (<b>threshold = {threshold:.2f}</b>).
                    </p>
                    <div style="margin-top: 0.75rem; font-size: 0.95rem; color: #5d4037;">
                        <b>💡 Actionable Recommendations:</b>
                        <ul style="margin: 0.25rem 0 0 0; padding-left: 1.5rem; line-height: 1.4;">
                            <li><b>Lower the Similarity Threshold:</b> Drag the slider in the sidebar to a lower value (e.g. <b>0.15 or 0.20</b>) to allow broader semantic matches.</li>
                            <li><b>Generalize your Query:</b> Focus on primary keywords or specific legal terms (e.g., use <i>"cheating land dispute IPC 420"</i> instead of a long specific narrative).</li>
                            <li><b>Try Alternative Sections:</b> Search directly by IPC sections using the **Citation Search** tool or explore the full corpus in the **Dataset Browser**.</li>
                        </ul>
                    </div>
                </div>
                """.format(threshold=similarity_threshold), unsafe_allow_html=True)


# ─────────────────────────────────────────────
# PAGE 3: Citation Search
# ─────────────────────────────────────────────

elif page == "📄 Citation Search":
    st.header("Citation Parsing & Validation Engine")
    st.markdown("""
    Extract, classify, and validate legal citations from any text.
    Supports: AIR citations, SCC, CrLJ, internal case references, IPC sections, NDPS Act, IT Act.
    """)

    col1, col2 = st.columns([3, 1])
    with col1:
        citation_text = st.text_area(
            "Input Text (paste judgment excerpt or case notes)",
            placeholder="e.g. The court relied on AIR 2019 SC 2341 and IND003 for the proposition that IPC Section 379 requires recovery of stolen property...",
            height=150,
        )
    with col2:
        limit = st.number_input("Max results", 1, 50, 10)

    col_v, _ = st.columns([1, 3])
    with col_v:
        single_citation = st.text_input("Validate single citation", placeholder="AIR 2019 SC 2341")

    c1, c2 = st.columns(2)
    with c1:
        if st.button("🔍 Extract Citations", type="primary"):
            if citation_text:
                with st.spinner("Parsing citations..."):
                    result = api_post("/search/citations", {"query": citation_text, "limit": limit})
                if result:
                    st.success(f"Found {result['total_found']} citations")

                    st.subheader("By Type")
                    for ctype, items in result.get("extracted_by_type", {}).items():
                        if items:
                            st.markdown(f"**{ctype.replace('_', ' ').title()}:** {', '.join(str(i) for i in items)}")

                    st.subheader("IPC Sections")
                    ipc = result.get("ipc_sections_found", [])
                    if ipc:
                        badges = " ".join([f'<span class="ipc-badge">{s}</span>' for s in ipc])
                        st.markdown(badges, unsafe_allow_html=True)

                    st.subheader("Validation Results")
                    if result.get("validation_results"):
                        df = pd.DataFrame(result["validation_results"])
                        st.dataframe(df, use_container_width=True)

    with c2:
        if st.button("✅ Validate Citation") and single_citation:
            result = api_get("/citations/validate", params={"citation": single_citation})
            if result:
                valid = result.get("is_valid", False)
                icon = "✅" if valid else "❌"
                st.markdown(f"""
                **Citation:** `{result['citation']}`  
                **Valid:** {icon} {'Yes' if valid else 'No'}  
                **Type:** {result['type']}  
                **Confidence:** {result['confidence']*100:.0f}%  
                **Message:** {result['message']}
                """)


# ─────────────────────────────────────────────
# PAGE 4: Graph Explorer
# ─────────────────────────────────────────────

elif page == "🕸️ Graph Explorer":
    st.header("Citation Graph Visualization")
    st.markdown("""
    Explore the citation knowledge graph. Enter a case ID to visualize its citation network,
    similar cases, and legal relationships.
    """)

    cases_data = api_get("/cases", params={"limit": 50})
    case_options = [""] + [r["case_id"] for r in cases_data.get("cases", [])] if cases_data else [""]

    col1, col2 = st.columns([2, 1])
    with col1:
        case_id = st.selectbox("Select Case ID", case_options)
    with col2:
        depth = st.slider("Traversal Depth", 1, 3, 2)

    if st.button("🕸️ Visualize Graph", type="primary") and case_id:
        col_graph, col_info = st.columns([2, 1])

        with col_graph:
            with st.spinner("Loading graph..."):
                graph_data = api_get(f"/graph/{case_id}")

            if graph_data:
                # Build pyvis network
                net = Network(
                    height="500px",
                    width="100%",
                    bgcolor="#0e1117",
                    font_color="white",
                    directed=True,
                )
                net.set_options("""
                var options = {
                  "nodes": {"borderWidth": 2, "shadow": true},
                  "edges": {"arrows": {"to": {"enabled": true}}, "shadow": true},
                  "physics": {"stabilization": {"enabled": true}}
                }
                """)

                # Color map
                color_map = {
                    "LegalCase": "#4A90D9",
                    "Citation": "#E8A838",
                    "IPCSection": "#7BC47F",
                    "Strategy": "#E87070",
                }

                for node in graph_data["nodes"]:
                    color = color_map.get(node["node_type"], "#aaa")
                    net.add_node(
                        node["id"],
                        label=node["label"][:25],
                        color=color,
                        title=f"{node['node_type']}: {node['id']}",
                        size=25 if node["id"] == case_id else 15,
                    )

                for edge in graph_data["edges"]:
                    net.add_edge(
                        edge["source"],
                        edge["target"],
                        title=edge["relationship"],
                        label=edge["relationship"][:20],
                    )

                # Render to HTML
                with tempfile.NamedTemporaryFile(delete=False, suffix=".html") as tmp:
                    net.save_graph(tmp.name)
                    with open(tmp.name, "r") as f:
                        html_content = f.read()
                    os.unlink(tmp.name)

                st.components.v1.html(html_content, height=520)

                # Legend
                st.markdown("""
                **Legend:**
                🔵 LegalCase — 🟡 Citation — 🟢 IPCSection — 🔴 Strategy
                """)

        with col_info:
            st.subheader("Graph Stats")
            if graph_data:
                st.metric("Nodes", len(graph_data["nodes"]))
                st.metric("Edges", len(graph_data["edges"]))

                # Node type breakdown
                from collections import Counter
                type_counts = Counter(n["node_type"] for n in graph_data["nodes"])
                st.markdown("**Node Types:**")
                for ntype, count in type_counts.items():
                    st.markdown(f"- {ntype}: {count}")

        # Traversal details
        with st.expander("📊 Graph Traversal Details"):
            traverse_data = api_post("/graph/traverse", {"case_id": case_id, "depth": depth})
            if traverse_data:
                st.json(traverse_data)


# ─────────────────────────────────────────────
# PAGE 5: Dataset Browser
# ─────────────────────────────────────────────

elif page == "📚 Dataset Browser":
    st.header("Indian Legal Judgment Dataset")
    st.markdown("Browse the annotated Indian legal case records powering this system.")

    # Filters
    col1, col2, col3 = st.columns(3)
    with col1:
        filter_type = st.selectbox("Filter by Case Type", ["All", "theft", "murder", "cheating_fraud",
            "domestic_violence", "narcotics", "robbery", "commercial_dispute",
            "family_matrimonial", "cyber_crime"])
    with col2:
        filter_outcome = st.selectbox("Filter by Outcome", ["All", "Conviction", "Acquittal"])
    with col3:
        filter_evidence = st.selectbox("Filter by Evidence", ["All", "strong", "moderate", "weak"])

    params = {}
    if filter_type != "All":
        params["case_type"] = filter_type
    if filter_outcome != "All":
        params["outcome"] = filter_outcome

    data = api_get("/cases", params={**params, "limit": 50})

    if data:
        cases = data.get("cases", [])

        if filter_evidence != "All":
            cases = [c for c in cases if c.get("evidence_strength") == filter_evidence]

        st.markdown(f"Showing **{len(cases)}** cases")

        for case in cases:
            with st.expander(f"📄 {case['case_id']} — {case['case_name']} ({case['year']})"):
                c1, c2 = st.columns([3, 1])
                with c1:
                    st.markdown(f"**Court:** {case['court']} | **Judge:** {case.get('judge', 'N/A')}")
                    st.markdown(f"**Facts:** {case['facts'][:300]}...")
                    st.markdown(f"**Strategy:** _{case['strategy']}_")
                    st.markdown(f"**Judgment:** {case['judgment'][:200]}...")
                with c2:
                    st.markdown(f"**Outcome:** {case['outcome']}")
                    st.markdown(f"**Evidence:** {case['evidence_strength']}")
                    ipc = case.get("ipc_sections", [])
                    if ipc:
                        st.markdown("**IPC Sections:**")
                        for sec in ipc:
                            st.markdown(f"- `{sec}`")
                    cits = case.get("citations", [])
                    if cits:
                        st.markdown("**Citations:**")
                        for c in cits[:3]:
                            st.markdown(f"- `{c}`")

        # Summary charts
        st.markdown("---")
        st.subheader("Dataset Overview")
        all_data = api_get("/cases", params={"limit": 100})
        if all_data:
            df = pd.DataFrame(all_data["cases"])
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                fig1 = px.pie(df, names="case_type", title="Cases by Type")
                st.plotly_chart(fig1, use_container_width=True)
            with col_b:
                fig2 = px.pie(df, names="outcome", title="Cases by Outcome",
                              color_discrete_sequence=px.colors.qualitative.Set2)
                st.plotly_chart(fig2, use_container_width=True)
            with col_c:
                fig3 = px.bar(df.groupby("year").size().reset_index(name="count"),
                              x="year", y="count", title="Cases by Year")
                st.plotly_chart(fig3, use_container_width=True)

        # Citation authority
        auth_data = api_get("/citations/authority")
        if auth_data:
            st.subheader("Citation Authority Rankings")
            auth_df = pd.DataFrame(auth_data["rankings"])
            fig4 = px.bar(auth_df, x="case_id", y="authority_score",
                          title="Case Citation Authority (PageRank-style)",
                          color="authority_score",
                          color_continuous_scale="Blues")
            st.plotly_chart(fig4, use_container_width=True)


# ─────────────────────────────────────────────
# PAGE 6: System Health
# ─────────────────────────────────────────────

elif page == "💡 System Health":
    st.header("System Health Monitor")

    if st.button("🔄 Refresh Status"):
        st.rerun()

    health = api_get("/health")

    if health:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("System Status", health["status"].upper())
        col2.metric("Neo4j", health["neo4j"])
        col3.metric("Vector Store", health["vector_store"])
        col4.metric("Dataset", "✅ Loaded" if health["dataset_loaded"] else "❌ Not Loaded")

        st.markdown(f"**Embedding Model:** `{health['embedding_model']}`")

        if health["neo4j"] == "connected":
            st.success("✅ Neo4j Knowledge Graph: Connected")
        else:
            st.warning("⚠️ Neo4j: Offline. Graph features degraded. Run Neo4j with Docker.")

    st.markdown("---")
    st.subheader("System Architecture")
    st.markdown("""
    ```
    User Input (Advocate Case Details)
         │
         ▼
    FastAPI Backend (Port 8000)
         │
         ├──► EmbeddingPipeline
         │         └── SentenceTransformer (all-MiniLM-L6-v2)
         │         └── FAISS IndexFlatIP (cosine similarity)
         │
         ├──► HybridRetrievalPipeline
         │         ├── [Stage 2] FAISS Semantic Search → Top-K
         │         ├── [Stage 3] Neo4j Graph Expansion
         │         ├── [Stage 4] Candidate Pool Merge
         │         ├── [Stage 5] Hybrid Scoring (α·semantic + β·graph + γ·authority)
         │         └── [Stage 6] Ranking
         │
         ├──► RankingEngine
         │         ├── Top-1 Strategy Selection
         │         ├── IPC Section Analysis (rule-based)
         │         ├── Confidence Computation
         │         └── Reasoning Generation
         │
         └──► Neo4j Knowledge Graph
                   ├── LegalCase nodes
                   ├── Citation nodes
                   ├── IPCSection nodes
                   ├── Strategy nodes
                   └── CITES / SIMILAR_TO / USES_SECTION edges
    ```
    """)

    st.subheader("Docker Services")
    st.markdown("""
    | Service | Port | Purpose |
    |---------|------|---------|
    | FastAPI Backend | 8000 | REST API, Graph-RAG pipeline |
    | Streamlit Frontend | 8501 | Dashboard UI |
    | Neo4j Database | 7474, 7687 | Knowledge graph |
    """)
