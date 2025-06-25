import csv
import os
import networkx as nx
import matplotlib.pyplot as plt

def visualize_triples(tsv_path, save=True):
    G = nx.DiGraph()

    # 读取三元组文件
    with open(tsv_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='\t')
        next(reader)  # 跳过表头
        for subj, pred, obj in reader:
            G.add_node(subj)
            G.add_node(obj)
            G.add_edge(subj, obj, label=pred)

    # 尝试使用 Graphviz 的布局（更整齐）
    try:
        pos = nx.nx_agraph.graphviz_layout(G, prog='dot')
    except:
        print("⚠️ Graphviz 不可用，使用 spring_layout")
        pos = nx.spring_layout(G, k=0.5)

    # 可视化设置
    plt.figure(figsize=(14, 10))
    nx.draw(G, pos, with_labels=True, node_color="lightblue", node_size=2500, font_size=10, arrows=True)
    edge_labels = nx.get_edge_attributes(G, 'label')
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='darkgreen', font_size=9)

    plt.title("Knowledge Graph", fontsize=16)
    plt.axis('off')
    plt.tight_layout()

    # ⬇️ 保存图像
    if save:
        base_dir = os.path.dirname(tsv_path)
        base_name = os.path.splitext(os.path.basename(tsv_path))[0].replace("_triples", "")
        graph_dir = os.path.join(base_dir, "graph")
        os.makedirs(graph_dir, exist_ok=True)
        graph_path = os.path.join(graph_dir, f"{base_name}_graph.png")
        plt.savefig(graph_path, dpi=300)
        print(f"📁 图谱已保存至: {graph_path}")

    plt.show()

# 使用方式
visualize_triples("result/6.4/sports/res/4_test_triples.tsv")
