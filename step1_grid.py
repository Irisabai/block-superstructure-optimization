import networkx as nx
G= nx.DiGraph()
G.add_edges_from([
    ('A', 'B', {'d': 1}),
    ('C', 'D', {'d': 1}),
    ('A', 'C', {'d': 2}),
    ('B', 'D', {'d': 2}),
])

print('blocks = ', list(G.nodes()))
for u,v,data in G.edges(data=True):
    direction = 'horizontal' if data['d'] == 1 else 'vertical'
    print(f"Edge ({u}, {v}) is {direction}")

for node in G.nodes():
    out_edges = list(G.out_edges(node))
    in_edges = list(G.in_edges(node))
    print(f"Node {node} has out edges: {out_edges} and in edges: {in_edges}")