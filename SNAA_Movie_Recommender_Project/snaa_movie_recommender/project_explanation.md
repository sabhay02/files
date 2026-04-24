# 🎓 SNAA Project: Code & Graph Generation Guide

This guide is designed to help you understand exactly how your code works and how the graphs are generated, so you can confidently explain it to your teacher.

---

## 🏗️ 1. How the Code Works (Step-by-Step)

The code is broken down into several modular classes inside `recommender.py`. Here is how data flows from raw CSVs to actual recommendations.

### Step 1: `DataLoader` (Data Acquisition)
* **What it does:** Reads `ratings.csv` and `movies.csv`.
* **How it works:** 
  * It uses `MinMaxScaler` to normalize movie ratings to a scale between `0` and `1`. 
  * It creates a **User-Item Matrix** using a pivot table, where rows are Users, columns are Movies, and the cells are the ratings.

### Step 2: `BipartiteGraph` (Unit I: Graph Fundamentals)
* **What it does:** Builds a graph where there are two distinct types of nodes: Users and Movies.
* **How it works:** If a User watched a Movie and rated it $\ge 3.5$, an edge (line) is drawn between them. The weight of the edge is the user's rating.

### Step 3: `MovieSimilarityGraph` (Network Projection)
* **What it does:** Converts the User-Movie graph into a **Movie-Movie network**.
* **How it works:** It uses **Cosine Similarity** on the User-Item matrix. If two movies are frequently rated similarly by the exact same users, they will have a high cosine similarity score. The code connects movies with an edge if their similarity is $> 0.05$, keeping only the Top 10 strongest connections for each movie to keep the graph manageable.

### Step 4: `NetworkMetrics` (Unit II: Centrality Measures)
* **What it does:** Calculates mathematical properties for every movie using the `NetworkX` library.
* **How it works:** 
  * **PageRank:** Identifies movies that are connected to other highly influential movies.
  * **Betweenness:** Finds movies that act as a bridge between two different genres or clusters.
  * **Influence Score:** A custom formula combining 30% PageRank, 25% Degree, 20% Eigenvector, 15% Betweenness, and 10% Closeness.

### Step 5: `CommunityDetector` (Unit III: Community Detection)
* **What it does:** Groups movies into "clusters" or "communities" without looking at their actual genres.
* **How it works:** It uses the **Greedy Modularity Optimization** algorithm. This algorithm groups nodes together to maximize "modularity" (Q-score), meaning there are many edges inside the group and very few edges pointing outside the group.

### Step 6: `HybridRecommender` (The Recommendation Engine)
* **What it does:** Scores candidate movies to figure out what to recommend.
* **How it works:** For a "seed" movie, it finds neighbors in the graph. It calculates a final score based on a hybrid formula:
  * **35% Graph Similarity:** The Cosine Similarity edge weight.
  * **25% Network Influence:** The custom centrality score from Step 4.
  * **25% Genre Overlap:** Calculated using **Jaccard Similarity** (Intersection of genres divided by Union of genres).
  * **15% Community Bonus:** Adds a flat 0.15 score if the recommended movie is in the exact same mathematical community as the seed movie.

---

## 🎨 2. How the Graphs are Generated

All visualizations are created in `visualization.py` using `matplotlib` and `networkx`. Here is exactly how to explain them to your teacher:

### 1. `1_degree_distribution.png` (Scale-Free Property Check)
* **How it is generated:** It counts how many connections (degree $k$) each movie has, and plots the frequency $P(k)$.
* **What to tell your teacher:** "We plotted the degree distribution on a Log-Log scale. Because it roughly forms a straight downward-sloping line, it proves our movie network exhibits a **Scale-Free Property** (following a Power-Law distribution). This means the network has a few massive hubs (like highly popular movies) and many movies with very few connections."

### 2. `2_centrality_dashboard.png` (Metrics Distribution)
* **How it is generated:** It takes the dataframe of metrics computed in Step 4 and uses `matplotlib.pyplot.hist()` to create histograms.
* **What to tell your teacher:** "This dashboard visualizes the distribution of our calculated metrics. The vertical dashed lines represent the Mean and Median of the network. We can see that metrics like PageRank and Betweenness are heavily right-skewed, which aligns perfectly with the scale-free nature of the graph."

### 3. `3_community_analysis.png` (Cluster Breakdown)
* **How it is generated:** It uses the Python `Counter` class on the dictionary returned by the Greedy Modularity algorithm to count how many nodes belong to each Community ID.
* **What to tell your teacher:** "Using the Modularity algorithm, we detected distinct mathematical clusters in the network without looking at genres. The bar chart shows the size of the top communities. We also plotted the overall genre distribution to see if the mathematical clusters correlate with the content features."

### 4. `4_movie_network.png` (The Core Network Visualization)
* **How it is generated:** This is a force-directed graph. 
  * **Layout:** Uses `nx.spring_layout`, which simulates physics (springs between connected nodes) to pull highly similar movies closer together on the canvas.
  * **Node Size:** Scaled dynamically by multiplying the movie's **PageRank** score by a constant factor.
  * **Node Color:** Assigned sequentially from a color palette based on the **Community ID** the node belongs to.
  * **Edges:** The thickness (`linewidth`) is mapped to the Cosine Similarity edge weight.
* **What to tell your teacher:** "This is a subgraph of our most important movies. The spatial layout is force-directed, meaning similar movies are clustered physically close. The size of each circle is strictly proportional to its PageRank, highlighting the network hubs. The colors represent the unsupervised communities detected by the Greedy Modularity algorithm."

### 5. `5_recommendation_breakdown.png` (Explainable AI Plot)
* **How it is generated:** Uses `matplotlib` stacked bar charts (`ax.bar` with the `bottom` parameter) to stack three numerical arrays on top of each other.
* **What to tell your teacher:** "This plot demonstrates the transparency of our recommendation system. Instead of a black box, this stacked bar chart breaks down exactly *why* a movie was recommended, showing the exact mathematical proportions of Graph Similarity, Network Influence, and Genre Overlap that contributed to its final ranking."
