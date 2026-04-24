# 🎬 Network-Based Movie Recommendation System
### SNAA Project | LNMIIT Jaipur — CCE Department (6th Sem)

---

## 📌 Project Overview

This project implements a **hybrid network-based movie recommendation system** using Social Network Analysis (SNA) techniques. It combines graph theory, centrality measures, community detection, and content-based filtering to recommend movies to users.

---

## 🗂️ CIF (Course Intended Framework) Mapping

| Unit | Topic | Covered In |
|------|-------|-----------|
| Unit I — Introduction | Graph Theory, Network Types, Bipartite Graphs | `recommender.py` → `BipartiteGraph`, `MovieSimilarityGraph` |
| Unit II — Network Metrics | Degree, PageRank, Betweenness, Closeness, Eigenvector | `recommender.py` → `NetworkMetrics` |
| Unit III — Community & Diffusion | Community Detection (Greedy Modularity), Cascade intuition | `recommender.py` → `CommunityDetector` |
| Unit IV — Data Acquisition | CSV loading, preprocessing, network data structures | `recommender.py` → `DataLoader` |
| Unit V — Applications | Evaluation metrics (P@K, NDCG, MAP), comparison | `evaluation.py` → `Evaluator` |

---

## 📊 CO Mapping

| CO | Description | Module |
|----|-------------|--------|
| CO-1 | Graph fundamentals, network types | `BipartiteGraph`, `MovieSimilarityGraph` |
| CO-2 | Network measures, centrality | `NetworkMetrics`, `visualization.py` |
| CO-3 | Data acquisition, preprocessing | `DataLoader` |
| CO-4 | Community detection, diffusion | `CommunityDetector`, `HybridRecommender` |
| CO-5 | Research applications, evaluation | `Evaluator`, `NetworkHealthReport` |

---

## 🏗️ System Architecture

```
MovieLens Dataset (CSV)
         │
    ┌────▼──────┐
    │ DataLoader │  ← Unit IV (CO-3)
    └────┬──────┘
         │  ratings.csv + movies.csv
    ┌────▼──────────────┐
    │  BipartiteGraph    │  ← Unit I (CO-1)
    │  (User ↔ Movies)  │     Weighted edges = ratings
    └────┬──────────────┘
         │  Co-rating projection
    ┌────▼──────────────────┐
    │  MovieSimilarityGraph │  ← Unit I (CO-1)
    │  (Movie ↔ Movie)      │     Cosine similarity
    └────┬──────────────────┘
         │
    ┌────▼──────────────┐    ┌─────────────────────┐
    │  NetworkMetrics   │    │ CommunityDetector    │
    │  PageRank, Degree │    │ Greedy Modularity    │
    │  Betweenness, etc │    │ Q-modularity score   │
    └────┬──────────────┘    └────────┬────────────┘
         │   CO-2 (Unit II)           │  CO-4 (Unit III)
         └──────────┬─────────────────┘
                    │
            ┌───────▼──────────┐
            │ HybridRecommender│
            │ ─────────────── │
            │ 35% Graph Sim   │
            │ 25% Influence   │
            │ 25% Genre       │
            │ 15% Community   │
            └───────┬──────────┘
                    │
            ┌───────▼──────────┐
            │   Evaluator      │  ← Unit V (CO-5)
            │  P@K, R@K, NDCG │
            └──────────────────┘
```

---

## 🚀 Setup & Run

### 1. Install dependencies
```bash
pip install networkx pandas numpy scikit-learn matplotlib seaborn scipy
```

### 2. Download dataset (choose one)

**Option A — MovieLens Small (recommended)**
```
https://grouplens.org/datasets/movielens/latest/
```
Download `ml-latest-small.zip`, extract to `data/`

**Option B — Kaggle Movies Dataset**
```
https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset
```
Download `ratings.csv` and `movies_metadata.csv`, place in `data/`

**Option C — Use synthetic data (built-in)**
```bash
python3 generate_data.py  # Creates 500 movies, 1000 users
```

### 3. Update paths in `main.py`
```python
RATINGS_PATH = 'data/ml-latest-small/ratings.csv'
MOVIES_PATH  = 'data/ml-latest-small/movies.csv'
```

### 4. Run
```bash
python3 main.py
```

---

## 📁 Project Structure

```
snaa_movie_recommender/
├── main.py              # Pipeline runner
├── recommender.py       # Core SNA recommendation engine
│   ├── DataLoader           # CO-3
│   ├── BipartiteGraph       # CO-1
│   ├── MovieSimilarityGraph # CO-1, CO-2
│   ├── NetworkMetrics       # CO-2
│   ├── CommunityDetector    # CO-4
│   └── HybridRecommender    # CO-1,2,3,4
├── visualization.py     # 5 types of plots
├── evaluation.py        # CO-5 metrics
├── requirements.txt
├── README.md
├── data/
│   ├── ratings.csv
│   └── movies.csv
└── outputs/
    ├── 1_degree_distribution.png
    ├── 2_centrality_dashboard.png
    ├── 3_community_analysis.png
    ├── 4_movie_network.png
    ├── 5_recommendation_breakdown.png
    ├── movie_metrics.csv
    └── evaluation_results.csv
```

---

## 🔬 Key SNA Concepts Used

### 1. Bipartite Graph (Unit I)
- **Nodes**: Users + Movies (two disjoint sets)
- **Edges**: User rated Movie (weight = rating)
- Projects onto movie-movie similarity network

### 2. Centrality Measures (Unit II)
- **Degree Centrality**: How many movies a movie is similar to
- **PageRank**: Recursive importance (like Google's algorithm)
- **Betweenness**: Movies that act as bridges between clusters
- **Closeness**: How quickly a movie can reach all others
- **Eigenvector**: Connected to other high-influence movies

### 3. Community Detection (Unit III)
- **Algorithm**: Greedy Modularity Optimization
- **Metric**: Modularity Q (higher = better communities)
- **Use**: Recommend movies from same community

### 4. Hybrid Scoring Formula
```
score = 0.35 × GraphSimilarity
      + 0.25 × NetworkInfluence
      + 0.25 × GenreOverlap (Jaccard)
      + 0.15 × CommunityBonus
```

### 5. Evaluation Metrics (Unit V, CO-5)
- **Precision@K**: % of top-K recs that are relevant
- **Recall@K**: % of all relevant items captured in top-K
- **NDCG@K**: Normalized Discounted Cumulative Gain (rank-aware)
- **MAP@K**: Mean Average Precision

---

## 📚 References

1. T. Chakraborty, *Social Network Analysis*. Wiley India, 2021.
2. J. Scott, *Social Network Analysis*. Bloomsbury Academic, 2024.
3. F. Maxwell Harper and J. A. Konstan, "The MovieLens Datasets," *ACM TIIS*, 2015.
4. V. D. Blondel et al., "Fast unfolding of communities in large networks," *Journal of Statistical Mechanics*, 2008.
5. L. Page et al., "The PageRank citation ranking: Bringing order to the Web," Stanford, 1999.

---

*Submitted as part of SNAA (CCXX) Project — LNMIIT Jaipur, Even Semester, 3rd Year*
