"""
=============================================================
Network-Based Movie Recommendation System
SNAA Project — LNMIIT Jaipur, CCE Department
=============================================================
Covers COs: CO-1, CO-2, CO-3, CO-4
Units: I (Graph Theory), II (Network Metrics), 
       III (Community Detection), IV (Data Acquisition)
=============================================================
"""

import pandas as pd
import numpy as np
import networkx as nx
from collections import defaultdict
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
# 1. DATA LOADER
# ─────────────────────────────────────────────
class DataLoader:
    """
    Handles loading and preprocessing of MovieLens/Kaggle datasets.
    Unit IV - CO-3: Social Data Acquisition & Network Data Representations
    """

    def __init__(self, ratings_path: str, movies_path: str):
        self.ratings_path = ratings_path
        self.movies_path = movies_path
        self.ratings_df = None
        self.movies_df = None

    def load(self) -> tuple:
        self.ratings_df = pd.read_csv(self.ratings_path)
        self.movies_df  = pd.read_csv(self.movies_path)

        # Normalize rating to [0, 1]
        scaler = MinMaxScaler()
        self.ratings_df['rating_norm'] = scaler.fit_transform(
            self.ratings_df[['rating']]
        )

        print(f"[DataLoader] Loaded {len(self.ratings_df):,} ratings | "
              f"{len(self.movies_df):,} movies | "
              f"{self.ratings_df['userId'].nunique():,} users")
        return self.ratings_df, self.movies_df

    def get_user_item_matrix(self) -> pd.DataFrame:
        """Pivot table: rows=users, cols=movies, values=ratings (0 if not rated)."""
        return self.ratings_df.pivot_table(
            index='userId', columns='movieId',
            values='rating', fill_value=0
        )

    def get_genre_dict(self) -> dict:
        """Returns {movieId: [genre1, genre2, ...]}."""
        return {
            row['movieId']: row['genres'].split('|')
            for _, row in self.movies_df.iterrows()
        }


# ─────────────────────────────────────────────
# 2. BIPARTITE USER-MOVIE GRAPH
# ─────────────────────────────────────────────
class BipartiteGraph:
    """
    Constructs a bipartite graph: Users ←→ Movies (weighted by ratings).
    Unit I - CO-1: Graph Fundamentals, Directed/Weighted Networks
    """

    def __init__(self, ratings_df: pd.DataFrame, min_rating: float = 3.5):
        self.ratings_df = ratings_df
        self.min_rating = min_rating
        self.G = nx.Graph()

    def build(self) -> nx.Graph:
        filtered = self.ratings_df[self.ratings_df['rating'] >= self.min_rating]

        for _, row in filtered.iterrows():
            u_node = f"U_{int(row['userId'])}"
            m_node = f"M_{int(row['movieId'])}"
            self.G.add_node(u_node, bipartite=0, type='user')
            self.G.add_node(m_node, bipartite=1, type='movie')
            self.G.add_edge(u_node, m_node, weight=row['rating'])

        print(f"[BipartiteGraph] Nodes: {self.G.number_of_nodes():,} | "
              f"Edges: {self.G.number_of_edges():,}")
        return self.G

    def get_movie_nodes(self):
        return [n for n, d in self.G.nodes(data=True) if d.get('type') == 'movie']

    def get_user_nodes(self):
        return [n for n, d in self.G.nodes(data=True) if d.get('type') == 'user']


# ─────────────────────────────────────────────
# 3. MOVIE SIMILARITY GRAPH (CO-RATING NETWORK)
# ─────────────────────────────────────────────
class MovieSimilarityGraph:
    """
    Projects bipartite graph onto movie-movie network using co-rating similarity.
    Unit II - CO-2: Centrality Measures, Structural Analysis
    Unit III - CO-4: Community Detection
    """

    def __init__(self, user_item_matrix: pd.DataFrame, top_k: int = 10):
        self.matrix = user_item_matrix
        self.top_k  = top_k
        self.G = nx.Graph()
        self.similarity_matrix = None
        self.movie_ids = list(user_item_matrix.columns)

    def build(self) -> nx.Graph:
        print("[MovieSimilarityGraph] Computing cosine similarity...")
        sim = cosine_similarity(self.matrix.T)
        self.similarity_matrix = pd.DataFrame(
            sim,
            index=self.movie_ids,
            columns=self.movie_ids
        )

        # Add nodes
        for mid in self.movie_ids:
            self.G.add_node(mid, type='movie')

        # Add edges only for top-K similar pairs
        added = 0
        for i, mid_i in enumerate(self.movie_ids):
            row = self.similarity_matrix.iloc[i]
            top = row.nlargest(self.top_k + 1).iloc[1:]   # exclude self
            for mid_j, score in top.items():
                if score > 0.05 and not self.G.has_edge(mid_i, mid_j):
                    self.G.add_edge(mid_i, mid_j, weight=float(score))
                    added += 1

        print(f"[MovieSimilarityGraph] Nodes: {self.G.number_of_nodes():,} | "
              f"Edges: {self.G.number_of_edges():,}")
        return self.G

    def get_similarity(self, movie_a: int, movie_b: int) -> float:
        if self.similarity_matrix is None:
            return 0.0
        try:
            return float(self.similarity_matrix.loc[movie_a, movie_b])
        except KeyError:
            return 0.0


# ─────────────────────────────────────────────
# 4. NETWORK METRICS ENGINE
# ─────────────────────────────────────────────
class NetworkMetrics:
    """
    Computes SNA-based centrality and structural metrics for movies.
    Unit II - CO-2: Degree, Betweenness, Closeness, Eigenvector, PageRank
    """

    def __init__(self, G: nx.Graph):
        self.G = G
        self.metrics = {}

    def compute_all(self) -> pd.DataFrame:
        print("[NetworkMetrics] Computing centrality measures...")

        # Degree Centrality
        deg = nx.degree_centrality(self.G)

        # PageRank (most influential movies)
        pr = nx.pagerank(self.G, alpha=0.85, weight='weight', max_iter=200)

        # Betweenness Centrality (bridges between movie clusters)
        # Use approximation on large graphs
        if self.G.number_of_nodes() > 500:
            bet = nx.betweenness_centrality(self.G, k=100, weight='weight', normalized=True)
        else:
            bet = nx.betweenness_centrality(self.G, weight='weight', normalized=True)

        # Closeness Centrality
        cls = nx.closeness_centrality(self.G, distance='weight')

        # Eigenvector Centrality
        try:
            eig = nx.eigenvector_centrality(self.G, max_iter=500, weight='weight')
        except nx.PowerIterationFailedConvergence:
            eig = {n: 0.0 for n in self.G.nodes()}

        # Clustering Coefficient
        cc = nx.clustering(self.G, weight='weight')

        # Assemble
        records = []
        for node in self.G.nodes():
            records.append({
                'movieId':    node,
                'degree':     deg.get(node, 0),
                'pagerank':   pr.get(node, 0),
                'betweenness': bet.get(node, 0),
                'closeness':  cls.get(node, 0),
                'eigenvector': eig.get(node, 0),
                'clustering': cc.get(node, 0),
            })

        self.metrics = pd.DataFrame(records).set_index('movieId')

        # Composite influence score (weighted sum — CO-2)
        self.metrics['influence_score'] = (
            0.30 * self.metrics['pagerank']    +
            0.25 * self.metrics['degree']      +
            0.20 * self.metrics['eigenvector'] +
            0.15 * self.metrics['betweenness'] +
            0.10 * self.metrics['closeness']
        )

        # Normalize influence_score to [0,1]
        mn, mx = self.metrics['influence_score'].min(), self.metrics['influence_score'].max()
        self.metrics['influence_score'] = (self.metrics['influence_score'] - mn) / (mx - mn + 1e-9)

        print(f"[NetworkMetrics] Done. Top PageRank node: "
              f"{max(pr, key=pr.get)}")
        return self.metrics


# ─────────────────────────────────────────────
# 5. COMMUNITY DETECTION
# ─────────────────────────────────────────────
class CommunityDetector:
    """
    Detects movie communities (genres clusters) using Louvain / greedy modularity.
    Unit III - CO-4: Community Detection
    """

    def __init__(self, G: nx.Graph):
        self.G = G
        self.partition = {}
        self.community_map = {}   # node -> community_id

    def detect(self) -> dict:
        print("[CommunityDetector] Running Greedy Modularity community detection...")
        communities = list(
            nx.algorithms.community.greedy_modularity_communities(self.G, weight='weight')
        )
        for cid, community in enumerate(communities):
            for node in community:
                self.partition[node] = cid

        n_communities = len(communities)
        modularity = nx.algorithms.community.modularity(
            self.G, communities, weight='weight'
        )
        print(f"[CommunityDetector] Communities found: {n_communities} | "
              f"Modularity Q = {modularity:.4f}")

        self.community_map = self.partition
        return self.partition

    def get_community_of(self, movie_id: int) -> int:
        return self.partition.get(movie_id, -1)

    def get_movies_in_community(self, community_id: int) -> list:
        return [m for m, c in self.partition.items() if c == community_id]


# ─────────────────────────────────────────────
# 6. HYBRID RECOMMENDATION ENGINE
# ─────────────────────────────────────────────
class HybridRecommender:
    """
    Multi-signal hybrid recommender combining:
      (a) Graph similarity (CO-4)
      (b) Network centrality / influence (CO-2)
      (c) Community membership (CO-4)
      (d) Content-based genre overlap (CO-1)

    This directly applies concepts from all 5 Units of the SNAA CIF.
    """

    def __init__(
        self,
        movie_graph:    MovieSimilarityGraph,
        metrics:        pd.DataFrame,
        community:      CommunityDetector,
        movies_df:      pd.DataFrame,
        ratings_df:     pd.DataFrame,
        genre_dict:     dict,
    ):
        self.movie_graph = movie_graph
        self.metrics     = metrics
        self.community   = community
        self.movies_df   = movies_df.set_index('movieId')
        self.ratings_df  = ratings_df
        self.genre_dict  = genre_dict

        # Pre-compute avg ratings
        self.avg_ratings = (
            ratings_df.groupby('movieId')['rating']
            .agg(['mean', 'count'])
            .rename(columns={'mean': 'avg_rating', 'count': 'n_ratings'})
        )

    # ── collaborative: top-K similar by graph edge weight ──────────────
    def _graph_similar(self, seed_id: int, top_k: int = 20) -> dict:
        scores = {}
        if seed_id not in self.movie_graph.G:
            return scores
        for neighbor in self.movie_graph.G.neighbors(seed_id):
            w = self.movie_graph.G[seed_id][neighbor].get('weight', 0)
            scores[neighbor] = w
        return dict(sorted(scores.items(), key=lambda x: -x[1])[:top_k])

    # ── content-based: Jaccard genre overlap ───────────────────────────
    def _genre_score(self, seed_id: int, candidate_id: int) -> float:
        g1 = set(self.genre_dict.get(seed_id, []))
        g2 = set(self.genre_dict.get(candidate_id, []))
        if not g1 or not g2:
            return 0.0
        return len(g1 & g2) / len(g1 | g2)

    # ── community bonus ────────────────────────────────────────────────
    def _community_bonus(self, seed_id: int, candidate_id: int) -> float:
        c_seed = self.community.get_community_of(seed_id)
        c_cand = self.community.get_community_of(candidate_id)
        return 0.15 if (c_seed == c_cand and c_seed != -1) else 0.0

    # ── main recommend function ────────────────────────────────────────
    def recommend(
        self,
        seed_movie_id: int,
        top_n: int = 10,
        already_seen: list = None,
        weights: dict = None,
    ) -> pd.DataFrame:
        """
        Returns top-N movie recommendations for a given seed movie.

        Parameters
        ----------
        seed_movie_id : int   – movie to base recommendations on
        top_n         : int   – number of results
        already_seen  : list  – movie IDs to exclude
        weights       : dict  – override scoring weights
        """
        already_seen = set(already_seen or [seed_movie_id])
        w = weights or {
            'similarity':  0.35,
            'influence':   0.25,
            'genre':       0.25,
            'community':   0.15,
        }

        # Candidate pool: graph neighbors + community mates
        graph_sim  = self._graph_similar(seed_movie_id, top_k=50)
        community_id = self.community.get_community_of(seed_movie_id)
        community_movies = self.community.get_movies_in_community(community_id)

        candidates = set(graph_sim.keys()) | set(community_movies)
        candidates -= already_seen

        if not candidates:
            return pd.DataFrame()

        records = []
        for mid in candidates:
            if mid not in self.metrics.index:
                continue

            sim_score       = graph_sim.get(mid, 0.0)
            influence_score = float(self.metrics.loc[mid, 'influence_score'])
            genre_score     = self._genre_score(seed_movie_id, mid)
            community_bonus = self._community_bonus(seed_movie_id, mid)

            hybrid = (
                w['similarity']  * sim_score       +
                w['influence']   * influence_score +
                w['genre']       * genre_score      +
                w['community']   * community_bonus
            )

            avg_r   = self.avg_ratings.loc[mid, 'avg_rating'] if mid in self.avg_ratings.index else 0
            n_rates = self.avg_ratings.loc[mid, 'n_ratings']  if mid in self.avg_ratings.index else 0

            title  = self.movies_df.loc[mid, 'title']  if mid in self.movies_df.index else f"Movie {mid}"
            genres = self.movies_df.loc[mid, 'genres'] if mid in self.movies_df.index else ""

            records.append({
                'movieId':         mid,
                'title':           title,
                'genres':          genres,
                'hybrid_score':    round(hybrid, 4),
                'similarity':      round(sim_score, 4),
                'influence':       round(influence_score, 4),
                'genre_overlap':   round(genre_score, 4),
                'avg_rating':      round(avg_r, 2),
                'num_ratings':     int(n_rates),
                'community_id':    self.community.get_community_of(mid),
            })

        result = pd.DataFrame(records)
        result = result.sort_values('hybrid_score', ascending=False).head(top_n)
        result.index = range(1, len(result) + 1)
        return result

    # ── recommend for a user ───────────────────────────────────────────
    def recommend_for_user(self, user_id: int, top_n: int = 10) -> pd.DataFrame:
        """
        For a given user, find their top-rated movie as seed,
        then recommend based on that.
        """
        user_ratings = self.ratings_df[self.ratings_df['userId'] == user_id]
        if user_ratings.empty:
            print(f"[Recommender] No ratings found for user {user_id}")
            return pd.DataFrame()

        # Seed = highest-rated movie by user
        seed = int(user_ratings.sort_values('rating', ascending=False).iloc[0]['movieId'])
        seen = list(user_ratings['movieId'].astype(int))

        print(f"[Recommender] User {user_id} seed movie: "
              f"{self.movies_df.loc[seed, 'title'] if seed in self.movies_df.index else seed}")

        return self.recommend(seed, top_n=top_n, already_seen=seen)
