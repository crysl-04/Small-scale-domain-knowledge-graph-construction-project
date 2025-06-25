import networkx as nx
import matplotlib.pyplot as plt

def load_triples(file_path):
    triples = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                head, rel, tail = line.strip().split('\t')
                triples.append((head, rel, tail))
    return triples

def draw_kg(triples, title):
    G = nx.DiGraph()
    for head, rel, tail in triples:
        G.add_node(head)
        G.add_node(tail)
        G.add_edge(head, tail, label=rel)

    plt.figure(figsize=(12, 8))
    pos = nx.spring_layout(G, k=0.5)
    nx.draw(G, pos, with_labels=True, node_color='skyblue', node_size=1000, font_size=10, arrowsize=20)
    edge_labels = nx.get_edge_attributes(G, 'label')
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='red', font_size=8)
    plt.title(title)
    plt.show()

# 文件路径
train_path = 'train_base.tsv'
valid_path = 'valid_base.tsv'
test_path = 'test_base.tsv'

# 载入三元组
train_triples = load_triples(train_path)
valid_triples = load_triples(valid_path)
test_triples = load_triples(test_path)

# 分别绘图
draw_kg(train_triples, 'Train Knowledge Graph')
draw_kg(valid_triples, 'Valid Knowledge Graph')
draw_kg(test_triples, 'Test Knowledge Graph')
