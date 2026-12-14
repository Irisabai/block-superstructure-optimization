import networkx as nx
import pyomo.environ as pyo
import matplotlib.pyplot as plt

# ========== 1. 2x2 网格与输入数据（含化学反应 c1 + c2 -> c3） ==========
G = nx.DiGraph()
G.add_edges_from([
    ('A', 'B', {'d': 1}),
    ('C', 'D', {'d': 1}),
    ('A', 'C', {'d': 2}),
    ('B', 'D', {'d': 2}),
])

blocks = list(G.nodes)
edges = list(G.edges)
components = ['c1', 'c2', 'c3']
products = ['P1', 'P2', 'P3']
seps = ['S1', 'S2']
rxns = ['R1']

# 进料只含原料 c1、c2（不含产物 c3，迫使程序必须自动选块发生反应）
feed_in = {('A', 'c1'): 60.0, ('A', 'c2'): 50.0, ('A', 'c3'): 0.0}

# 反应参数：R1: c1 + c2 -> c3，以 c2 为关键反应物，定转化率 80%
rxn_data = {
    'R1': {
        'nu': {'c1': -1.0, 'c2': -1.0, 'c3': 1.0},  # 化学计量数（反应物为负，产物为正）
        'key': 'c2',                                 # 关键反应物
        'conv': 0.80,                                # 关键反应物转化率
        'fix_cost': 150.0,                           # 反应器固定成本
        'var_cost': 1.5,                             # 单位反应进度变动成本
    }
}

# 产品要求：P3 为主产物 c3，P1/P2 为未反应原料回收流
prod_specs = {
    'P1': {'min_flow': 15.0, 'key': 'c1', 'min_purity': 0.90},
    'P2': {'min_flow': 10.0, 'key': 'c2', 'min_purity': 0.70},
    'P3': {'min_flow': 35.0, 'key': 'c3', 'min_purity': 0.90},
}

# 候选分离器参数与简化线性成本
sep_data = {
    'S1': {'tau': {'c1': 0.95, 'c2': 0.05, 'c3': 0.00}, 'fix_cost': 100.0, 'var_cost': 2.0},
    'S2': {'tau': {'c1': 0.98, 'c2': 0.94, 'c3': 0.05}, 'fix_cost': 110.0, 'var_cost': 1.8},
}

BIG_M = 150.0  # 流量上界 FU

# ========== 2. 建立 Pyomo 模型与决策变量 ==========
m = pyo.ConcreteModel()

# 连续变量
m.FP       = pyo.Var(edges, components, domain=pyo.NonNegativeReals)
m.FN       = pyo.Var(edges, components, domain=pyo.NonNegativeReals)
m.phi      = pyo.Var(blocks, components, domain=pyo.NonNegativeReals)      # 反应前入口流率
m.phi_out  = pyo.Var(blocks, components, domain=pyo.NonNegativeReals)      # 反应后出口流率（新增）
m.xi       = pyo.Var(blocks, rxns, domain=pyo.NonNegativeReals)            # 反应进度（新增）
m.P        = pyo.Var(blocks, components, products, domain=pyo.NonNegativeReals)
m.F_sep_in = pyo.Var(edges, seps, domain=pyo.NonNegativeReals)

# 二元变量 (程序自动决策)
m.z_plus    = pyo.Var(edges, domain=pyo.Binary)             # 1: 正向 u->v, 0: 负向 v->u
m.z_sep     = pyo.Var(edges, seps, domain=pyo.Binary)       # 1: 边 e 放分离器 s
m.z_rxn     = pyo.Var(blocks, rxns, domain=pyo.Binary)      # 1: 方块 b 启用反应 r（新增）
m.z_prod    = pyo.Var(blocks, products, domain=pyo.Binary)  # 1: 块 b 出产品 p
m.z_unres_p = pyo.Var(edges, domain=pyo.Binary)             # 1: 边 e 为活跃正向非受限流
m.z_unres_n = pyo.Var(edges, domain=pyo.Binary)             # 1: 边 e 为活跃负向非受限流

# ========== 3. 物料衡算（拆分反应前 phi 与反应后 phi_out） ==========
m.inlet_eq = pyo.Constraint(blocks, components, rule=lambda m, b, k:
    m.phi[b, k] == feed_in.get((b, k), 0.0)
    + sum(m.FP[e, k] for e in G.in_edges(b))
    + sum(m.FN[e, k] for e in G.out_edges(b))
)

# 反应物料衡算：反应后流率 = 入口流率 + sum(nu * xi)
m.rxn_balance = pyo.Constraint(blocks, components, rule=lambda m, b, k:
    m.phi_out[b, k] == m.phi[b, k] + sum(rxn_data[r]['nu'][k] * m.xi[b, r] for r in rxns)
)

# 出口分配衡算（基于反应后流率 phi_out）
m.balance_eq = pyo.Constraint(blocks, components, rule=lambda m, b, k:
    m.phi_out[b, k] == sum(m.FP[e, k] for e in G.out_edges(b))
    + sum(m.FN[e, k] for e in G.in_edges(b))
    + sum(m.P[b, k, p] for p in products)
)

# ========== 3b. 反应逻辑与定转化率约束（Big-M 线性化） ==========
m.one_rxn_per_block = pyo.Constraint(blocks, rule=lambda m, b:
    sum(m.z_rxn[b, r] for r in rxns) <= 1
)
m.xi_ub = pyo.Constraint(blocks, rxns, rule=lambda m, b, r:
    m.xi[b, r] <= BIG_M * m.z_rxn[b, r]
)

def rxn_conv_ub(m, b, r):
    k_key = rxn_data[r]['key']
    coeff = rxn_data[r]['conv'] / abs(rxn_data[r]['nu'][k_key])
    return m.xi[b, r] - coeff * m.phi[b, k_key] <= BIG_M * (1 - m.z_rxn[b, r])

def rxn_conv_lb(m, b, r):
    k_key = rxn_data[r]['key']
    coeff = rxn_data[r]['conv'] / abs(rxn_data[r]['nu'][k_key])
    return m.xi[b, r] - coeff * m.phi[b, k_key] >= -BIG_M * (1 - m.z_rxn[b, r])

m.rxn_conv_ub = pyo.Constraint(blocks, rxns, rule=rxn_conv_ub)
m.rxn_conv_lb = pyo.Constraint(blocks, rxns, rule=rxn_conv_lb)

# ========== 4. 边界流向与类型逻辑约束 ==========
m.one_sep = pyo.Constraint(edges, rule=lambda m, u, v:
    sum(m.z_sep[u, v, s] for s in seps) <= 1
)

m.unres_p_dir = pyo.Constraint(edges, rule=lambda m, u, v: m.z_unres_p[u, v] <= m.z_plus[u, v])
m.unres_n_dir = pyo.Constraint(edges, rule=lambda m, u, v: m.z_unres_n[u, v] <= 1 - m.z_plus[u, v])
m.unres_vs_sep = pyo.Constraint(edges, rule=lambda m, u, v:
    m.z_unres_p[u, v] + m.z_unres_n[u, v] <= 1 - sum(m.z_sep[u, v, s] for s in seps)
)

m.fp_ub = pyo.Constraint(edges, components, rule=lambda m, u, v, k:
    m.FP[u, v, k] <= BIG_M * m.z_plus[u, v]
)
m.fn_ub = pyo.Constraint(edges, components, rule=lambda m, u, v, k:
    m.FN[u, v, k] <= BIG_M * (1 - m.z_plus[u, v])
)
m.fp_active = pyo.Constraint(edges, components, rule=lambda m, u, v, k:
    m.FP[u, v, k] <= BIG_M * (m.z_unres_p[u, v] + sum(m.z_sep[u, v, s] for s in seps))
)
m.fn_active = pyo.Constraint(edges, components, rule=lambda m, u, v, k:
    m.FN[u, v, k] <= BIG_M * (m.z_unres_n[u, v] + sum(m.z_sep[u, v, s] for s in seps))
)

m.one_unres_out = pyo.Constraint(blocks, rule=lambda m, b:
    sum(m.z_unres_p[e] for e in G.out_edges(b))
    + sum(m.z_unres_n[e] for e in G.in_edges(b))
    + sum(m.z_prod[b, p] for p in products) <= 1
)

# ========== 5. 分离切割方程（关键：基于反应后流率 phi_out！） ==========
m.sep_pos_ub = pyo.Constraint(edges, seps, components, rule=lambda m, u, v, s, k:
    m.FP[u, v, k] - sep_data[s]['tau'][k] * m.phi_out[u, k] <= BIG_M * (2 - m.z_sep[u, v, s] - m.z_plus[u, v])
)
m.sep_pos_lb = pyo.Constraint(edges, seps, components, rule=lambda m, u, v, s, k:
    m.FP[u, v, k] - sep_data[s]['tau'][k] * m.phi_out[u, k] >= -BIG_M * (2 - m.z_sep[u, v, s] - m.z_plus[u, v])
)

m.sep_neg_ub = pyo.Constraint(edges, seps, components, rule=lambda m, u, v, s, k:
    m.FN[u, v, k] - sep_data[s]['tau'][k] * m.phi_out[v, k] <= BIG_M * (1 - m.z_sep[u, v, s] + m.z_plus[u, v])
)
m.sep_neg_lb = pyo.Constraint(edges, seps, components, rule=lambda m, u, v, s, k:
    m.FN[u, v, k] - sep_data[s]['tau'][k] * m.phi_out[v, k] >= -BIG_M * (1 - m.z_sep[u, v, s] + m.z_plus[u, v])
)

# ========== 6. 产品纯度与需求约束 ==========
m.one_prod_per_block = pyo.Constraint(blocks, rule=lambda m, b:
    sum(m.z_prod[b, p] for p in products) <= 1
)
m.one_block_per_prod = pyo.Constraint(products, rule=lambda m, p:
    sum(m.z_prod[b, p] for b in blocks) <= 1
)
m.prod_ub = pyo.Constraint(blocks, products, rule=lambda m, b, p:
    sum(m.P[b, k, p] for k in components) <= BIG_M * m.z_prod[b, p]
)
m.prod_purity = pyo.Constraint(blocks, products, rule=lambda m, b, p:
    m.P[b, prod_specs[p]['key'], p] >= prod_specs[p]['min_purity'] * sum(m.P[b, k, p] for k in components)
)
m.prod_demand = pyo.Constraint(products, rule=lambda m, p:
    sum(m.P[b, k, p] for b in blocks for k in components) >= prod_specs[p]['min_flow']
)

# ========== 7. 成本计算与目标函数（分离器成本 + 反应器成本） ==========
m.sep_in_pos = pyo.Constraint(edges, seps, rule=lambda m, u, v, s:
    m.F_sep_in[u, v, s] >= sum(m.phi_out[u, k] for k in components) - BIG_M * (2 - m.z_sep[u, v, s] - m.z_plus[u, v])
)
m.sep_in_neg = pyo.Constraint(edges, seps, rule=lambda m, u, v, s:
    m.F_sep_in[u, v, s] >= sum(m.phi_out[v, k] for k in components) - BIG_M * (1 - m.z_sep[u, v, s] + m.z_plus[u, v])
)

m.obj = pyo.Objective(
    expr=(
        sum(
            sep_data[s]['fix_cost'] * m.z_sep[u, v, s] + sep_data[s]['var_cost'] * m.F_sep_in[u, v, s]
            for (u, v) in edges for s in seps
        )
        + sum(
            rxn_data[r]['fix_cost'] * m.z_rxn[b, r] + rxn_data[r]['var_cost'] * m.xi[b, r]
            for b in blocks for r in rxns
        )
        + 0.01 * sum(m.z_unres_p[u, v] + m.z_unres_n[u, v] for (u, v) in edges)
    ),
    sense=pyo.minimize
)

# ========== 8. 求解并打印自动选出的反应-分离流程 ==========
solver = pyo.SolverFactory('appsi_highs')
res = solver.solve(m)
print("Solver status:", res.solver.termination_condition)
print(f"Optimal Total Cost = {pyo.value(m.obj):.2f}\n")

print("=== 选中的反应方块 ===")
for b in blocks:
    for r in rxns:
        if pyo.value(m.z_rxn[b, r]) > 0.5:
            print(f"  Block {b} 启用反应 {r} (c1 + c2 -> c3) | 反应进度 xi = {pyo.value(m.xi[b, r]):.2f} kmol/h")

print("\n=== 选中的分离设备 ===")
for (u, v) in edges:
    for s in seps:
        if pyo.value(m.z_sep[u, v, s]) > 0.5:
            direction = f"{u} -> {v}" if pyo.value(m.z_plus[u, v]) > 0.5 else f"{v} -> {u}"
            print(f"  边界 {direction} 启用 {s} | 入口处理量 = {pyo.value(m.F_sep_in[u, v, s]):.2f} kmol/h")

print("\n=== 活跃块间流股 ===")
for (u, v) in edges:
    fp_tot = sum(pyo.value(m.FP[u, v, k]) for k in components)
    fn_tot = sum(pyo.value(m.FN[u, v, k]) for k in components)
    if fp_tot > 1e-4:
        comp = {k: round(pyo.value(m.FP[u, v, k]), 2) for k in components}
        print(f"  {u} -> {v}: 总量 {fp_tot:.2f} | {comp}")
    elif fn_tot > 1e-4:
        comp = {k: round(pyo.value(m.FN[u, v, k]), 2) for k in components}
        print(f"  {v} -> {u}: 总量 {fn_tot:.2f} | {comp}")

print("\n=== 产品落点与纯度 ===")
for p in products:
    for b in blocks:
        if pyo.value(m.z_prod[b, p]) > 0.5:
            tot = sum(pyo.value(m.P[b, k, p]) for k in components)
            key = prod_specs[p]['key']
            pur = pyo.value(m.P[b, key, p]) / tot * 100
            print(f"  {p} 在 Block {b}: 总量 = {tot:.2f} kmol/h | {key} 纯度 = {pur:.2f}%")

# ========== 9. 用 NetworkX 还原活跃反应-分离流程图 ==========
G_flow = nx.DiGraph()

pos = {
    'Feed': (-0.9, 1.0),
    'A': (0.0, 1.0), 'B': (1.5, 1.0),
    'C': (0.0, 0.0), 'D': (1.5, 0.0),
}
prod_offset = {'A': (0.0, 1.65), 'B': (2.45, 1.0), 'C': (0.0, -0.65), 'D': (2.45, 0.0)}

G_flow.add_edge('Feed', 'A', label=f"Feed\n{sum(feed_in.values()):.1f}", kind='feed')

for (u, v) in edges:
    fp_tot = sum(pyo.value(m.FP[u, v, k]) for k in components)
    fn_tot = sum(pyo.value(m.FN[u, v, k]) for k in components)
    if fp_tot > 1e-4 or fn_tot > 1e-4:
        src, dst, tot = (u, v, fp_tot) if fp_tot > 1e-4 else (v, u, fn_tot)
        active_sep = [s for s in seps if pyo.value(m.z_sep[u, v, s]) > 0.5]
        if active_sep:
            G_flow.add_edge(src, dst, label=f"{active_sep[0]}\n{tot:.1f}", kind='sep')
        else:
            G_flow.add_edge(src, dst, label=f"Unres\n{tot:.1f}", kind='unres')

for p in products:
    for b in blocks:
        if pyo.value(m.z_prod[b, p]) > 0.5:
            tot = sum(pyo.value(m.P[b, k, p]) for k in components)
            key = prod_specs[p]['key']
            pur = pyo.value(m.P[b, key, p]) / tot * 100
            p_node = f"{p}\n({key}:{pur:.1f}%)"
            pos[p_node] = prod_offset[b]
            G_flow.add_edge(b, p_node, label=f"{tot:.1f}", kind='prod')

# 标出反应方块
rxn_blocks = {b for b in blocks if any(pyo.value(m.z_rxn[b, r]) > 0.5 for r in rxns)}
node_labels = {}
for n in G_flow.nodes:
    if n in rxn_blocks:
        r_active = [r for r in rxns if pyo.value(m.z_rxn[n, r]) > 0.5][0]
        xi_val = pyo.value(m.xi[n, r_active])
        node_labels[n] = f"{n}\n({r_active}: ξ={xi_val:.1f})"
    else:
        node_labels[n] = n

print("\n=== NetworkX 连通性检查 ===")
for node in G_flow.nodes:
    if node.startswith('P'):
        ok = nx.has_path(G_flow, 'Feed', node)
        print(f"  Feed -> {node.splitlines()[0]} 连通: {ok}")

# ========== 10. 绘图（粉色节点 = 反应方块） ==========
fig, ax = plt.subplots(figsize=(8.5, 5.0))
node_colors = [
    '#a8e6cf' if n == 'Feed' else
    '#ffd3b6' if n.startswith('P') else
    '#f3c6e8' if n in rxn_blocks else
    '#dcedc1'
    for n in G_flow.nodes
]
nx.draw_networkx_nodes(G_flow, pos, node_color=node_colors, node_size=2400, edgecolors='#333333', ax=ax)
nx.draw_networkx_labels(G_flow, pos, labels=node_labels, font_size=8.5, font_weight='bold', ax=ax)

edge_styles = [
    ('sep',   '#1f77b4', 'solid',  2.8),
    ('unres', '#7f7f7f', 'dashed', 1.8),
    ('feed',  '#2ca02c', 'solid',  2.2),
    ('prod',  '#ff7f0e', 'solid',  2.2),
]
for kind, color, style, width in edge_styles:
    elist = [(u, v) for u, v, d in G_flow.edges(data=True) if d['kind'] == kind]
    nx.draw_networkx_edges(
        G_flow, pos, edgelist=elist, edge_color=color, style=style,
        width=width, arrows=True, arrowsize=18, node_size=2400, ax=ax
    )

edge_labels = {(u, v): d['label'] for u, v, d in G_flow.edges(data=True)}
nx.draw_networkx_edge_labels(G_flow, pos, edge_labels=edge_labels, font_size=8, ax=ax)

ax.set_title(f"2x2 Reaction-Separation Flowsheet (c1 + c2 -> c3 | Cost = {pyo.value(m.obj):.2f})")
ax.axis('off')
plt.tight_layout()
plt.show()