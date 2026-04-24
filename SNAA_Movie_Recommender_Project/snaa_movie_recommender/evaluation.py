"""
evaluation.py — Recommendation System Evaluation
SNAA Project — LNMIIT Jaipur
CO-5: Contemporary Research Directions & Applications
"""

import pandas as pd
import numpy as np
from typing import List, Dict


class Evaluator:
    """
    Evaluates recommendation quality using standard IR metrics.
    CO-5: Compare contemporary SNA applications.
    """

    def __init__(self, ratings_df: pd.DataFrame, threshold: float = 4.0):
        self.ratings_df = ratings_df
        self.threshold  = threshold
        # Build ground-truth: {userId: set of liked movieIds}
        liked = ratings_df[ratings_df['rating'] >= threshold]
        self.ground_truth = (
            liked.groupby('userId')['movieId']
            .apply(set)
            .to_dict()
        )

    def precision_at_k(self, recommended: List[int], user_id: int, k: int = 10) -> float:
        relevant = self.ground_truth.get(user_id, set())
        top_k = recommended[:k]
        hits  = sum(1 for m in top_k if m in relevant)
        return hits / k if k > 0 else 0.0

    def recall_at_k(self, recommended: List[int], user_id: int, k: int = 10) -> float:
        relevant = self.ground_truth.get(user_id, set())
        if not relevant:
            return 0.0
        top_k = recommended[:k]
        hits  = sum(1 for m in top_k if m in relevant)
        return hits / len(relevant)

    def ndcg_at_k(self, recommended: List[int], user_id: int, k: int = 10) -> float:
        relevant = self.ground_truth.get(user_id, set())
        top_k = recommended[:k]
        dcg   = sum(
            1.0 / np.log2(i + 2)
            for i, m in enumerate(top_k) if m in relevant
        )
        idcg  = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
        return dcg / idcg if idcg > 0 else 0.0

    def mean_average_precision(self, recommended: List[int], user_id: int, k: int = 10) -> float:
        relevant = self.ground_truth.get(user_id, set())
        if not relevant:
            return 0.0
        hits, prec_sum = 0, 0.0
        for i, m in enumerate(recommended[:k]):
            if m in relevant:
                hits += 1
                prec_sum += hits / (i + 1)
        return prec_sum / min(len(relevant), k)

    def evaluate_users(self, recommender, n_users: int = 50, k: int = 10) -> pd.DataFrame:
        """
        Evaluate across n_users sampled users.
        """
        user_ids = list(self.ground_truth.keys())
        sample   = np.random.choice(user_ids, size=min(n_users, len(user_ids)), replace=False)

        records = []
        for uid in sample:
            rec_df = recommender.recommend_for_user(int(uid), top_n=k)
            if rec_df.empty:
                continue
            rec_list = rec_df['movieId'].tolist()

            records.append({
                'userId':  uid,
                f'P@{k}':  self.precision_at_k(rec_list, uid, k),
                f'R@{k}':  self.recall_at_k(rec_list, uid, k),
                f'NDCG@{k}': self.ndcg_at_k(rec_list, uid, k),
                f'MAP@{k}': self.mean_average_precision(rec_list, uid, k),
            })

        results = pd.DataFrame(records)
        print("\n" + "="*50)
        print(f"EVALUATION RESULTS (k={k}, users={len(results)})")
        print("="*50)
        if not results.empty:
            for col in results.columns[1:]:
                print(f"  {col:<12}: {results[col].mean():.4f} ± {results[col].std():.4f}")
        print("="*50)
        return results


class NetworkHealthReport:
    """
    Summarizes key graph-theoretic properties of the movie network.
    CO-1, CO-2: Graph properties, small-world, clustering.
    """

    def __init__(self, G):
        self.G = G

    def report(self) -> Dict:
        G = self.G
        largest_cc = max(nx.connected_components(G), key=len)
        H = G.subgraph(largest_cc)

        avg_clustering = nx.average_clustering(G, weight='weight')
        avg_degree     = np.mean([d for _, d in G.degree()])
        density        = nx.density(G)

        # Small-world: σ = (C/C_rand) / (L/L_rand)
        # Approximate since exact is expensive
        n = H.number_of_nodes()
        m = H.number_of_edges()
        L = nx.average_shortest_path_length(H) if n < 300 else -1
        C = avg_clustering
        C_rand = (2 * m) / (n * (n - 1)) if n > 1 else 0

        report = {
            'num_nodes':         G.number_of_nodes(),
            'num_edges':         G.number_of_edges(),
            'density':           round(density, 5),
            'avg_degree':        round(avg_degree, 3),
            'avg_clustering':    round(avg_clustering, 4),
            'largest_cc_size':   len(largest_cc),
            'avg_path_length':   round(L, 3) if L > 0 else 'N/A (large graph)',
            'is_scale_free_hint': 'Yes (heavy-tailed degree dist.)' if avg_degree < 10 else 'Possibly',
            'is_small_world_hint': 'Yes' if C > C_rand * 2 else 'No',
        }

        print("\n" + "="*50)
        print("NETWORK HEALTH REPORT")
        print("="*50)
        for k, v in report.items():
            print(f"  {k:<25}: {v}")
        print("="*50)
        return report


import networkx as nx  # re-import for NetworkHealthReport usage
