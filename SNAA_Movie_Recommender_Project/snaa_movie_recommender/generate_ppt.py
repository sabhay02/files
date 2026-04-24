import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

def create_presentation():
    prs = Presentation()

    # Define slide layouts
    title_slide_layout = prs.slide_layouts[0]
    bullet_slide_layout = prs.slide_layouts[1]
    image_slide_layout = prs.slide_layouts[5]

    def add_slide(title, points):
        slide = prs.slides.add_slide(bullet_slide_layout)
        title_shape = slide.shapes.title
        body_shape = slide.placeholders[1]
        
        title_shape.text = title
        
        tf = body_shape.text_frame
        for i, point in enumerate(points):
            p = tf.add_paragraph() if i > 0 else tf.paragraphs[0]
            p.text = point
            p.font.size = Pt(20)

    # Slide 1: Title
    slide = prs.slides.add_slide(title_slide_layout)
    title = slide.shapes.title
    subtitle = slide.placeholders[1]

    title.text = "SNAA Movie Recommender"
    subtitle.text = "Network-Based Movie Recommendation System\nUsing Social Network Analysis\n\nLNMIIT Jaipur - CCE Department"

    # Slide 2: Overview
    add_slide("Project Overview & Objectives", [
        "Objective: Build a hybrid movie recommendation system using Graph Theory and Social Network Analysis (SNA).",
        "Approach: Shift from traditional collaborative filtering to a network-based model for better explainability.",
        "Data: MovieLens dataset containing users, movies, and ratings.",
        "Key Concepts: Bipartite Graphs, Centrality Measures, Community Detection, and Content Filtering."
    ])

    # Slide 3: Network Construction
    add_slide("Network Construction (CO-1)", [
        "Step 1: Bipartite User-Movie Graph",
        " - Nodes are Users and Movies.",
        " - Edges represent a user's rating for a movie (Weight = Rating).",
        "Step 2: Movie-Movie Similarity Network",
        " - Projected from the bipartite graph using Cosine Similarity.",
        " - Two movies are connected if they are similarly rated by the exact same users.",
        " - Edges are filtered to keep only the top most meaningful connections."
    ])

    # Slide 4: Centrality Metrics
    add_slide("Network Centrality Metrics (CO-2)", [
        "We calculated mathematical properties for every movie using NetworkX:",
        " - PageRank: Identifies highly influential movies (connected to other hubs).",
        " - Betweenness: Finds movies bridging different genres or clusters.",
        " - Closeness: Movies that are 'close' to all others in the network.",
        " - Influence Score: A custom hybrid metric (30% PageRank, 25% Degree, etc.) used to rank movies globally."
    ])

    # Slide 5: Community & Recommendation
    add_slide("Community & Recommendation Engine (CO-4)", [
        "Community Detection:",
        " - Used Greedy Modularity Optimization to find mathematical clusters of movies.",
        " - Groups movies naturally without relying on preset genres.",
        "Hybrid Recommendation Formula:",
        " - 35% Graph Similarity (Cosine Similarity weight)",
        " - 25% Network Influence (Custom centrality score)",
        " - 25% Genre Overlap (Jaccard similarity)",
        " - 15% Community Bonus (If candidate shares the same mathematical community)"
    ])

    # Slide 6: Visualizations
    slide = prs.slides.add_slide(image_slide_layout)
    title_shape = slide.shapes.title
    title_shape.text = "Core Network Visualization"
    
    img_path_network = os.path.join("outputs", "4_movie_network.png")
    if os.path.exists(img_path_network):
        slide.shapes.add_picture(img_path_network, Inches(1), Inches(1.5), width=Inches(8))
    else:
        tf = slide.shapes.add_textbox(Inches(1), Inches(2), Inches(8), Inches(1)).text_frame
        tf.text = "(Run the recommender to generate network images in outputs/)"

    # Slide 7: Evaluation
    add_slide("Evaluation & Conclusion (CO-5)", [
        "Evaluation Metrics Used:",
        " - Precision@K: Percentage of recommendations that were actually relevant.",
        " - Recall@K: Percentage of total relevant items captured.",
        " - NDCG: Evaluates the ranking order of recommendations.",
        "Conclusion:",
        " - Network-based approaches provide highly explainable recommendations.",
        " - Combining graph similarity, network centrality, and content features provides highly robust suggestions."
    ])

    output_path = "SNAA_Presentation.pptx"
    prs.save(output_path)
    print(f"Presentation generated successfully: {output_path}")

if __name__ == "__main__":
    create_presentation()
