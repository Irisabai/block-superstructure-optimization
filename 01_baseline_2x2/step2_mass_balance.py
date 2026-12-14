import networkx as nx
import pyomo.environ as pyo

# ========== 1. 复用第一步的 2x2 网格 ==========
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

# 自行设定的示例输入
feed_in = {('A', 'c1'): 40.0, ('A', 'c2'): 30.0, ('A', 'c3'): 30.0}
tau = {
    'S1': {'c1': 0.95, 'c2': 0.05, 'c3': 0.00},  # 脱轻塔
    'S2': {'c1': 0.98, 'c2': 0.94, 'c3': 0.05},  # 脱重塔
}

# ========== 2. 建立 Pyomo 模型与连续变量 ==========
m = pyo.ConcreteModel()
m.FP  = pyo.Var(edges, components, domain=pyo.NonNegativeReals)          # 正向流量
m.FN  = pyo.Var(edges, components, domain=pyo.NonNegativeReals)          # 负向流量
m.phi = pyo.Var(blocks, components, domain=pyo.NonNegativeReals)         # 块总入口 (Eq. 13)
m.P   = pyo.Var(blocks, components, products, domain=pyo.NonNegativeReals)  # 产品流量

# ========== 3. 核心方程：入口定义 (Eq. 13) & 物料衡算 (Eq. 1) ==========
def inlet_rule(m, b, k):
    # 进入 b 的流量 = 外部进料 + 正向流入(in_edges的FP) + 负向流入(out_edges的FN)
    return m.phi[b, k] == (
        feed_in.get((b, k), 0.0)
        + sum(m.FP[e, k] for e in G.in_edges(b))
        + sum(m.FN[e, k] for e in G.out_edges(b))
    )
m.inlet_eq = pyo.Constraint(blocks, components, rule=inlet_rule)

def balance_rule(m, b, k):
    # 总入口 = 正向流出(out_edges的FP) + 负向流出(in_edges的FN) + 产品出料
    return m.phi[b, k] == (
        sum(m.FP[e, k] for e in G.out_edges(b))
        + sum(m.FN[e, k] for e in G.in_edges(b))
        + sum(m.P[b, k, p] for p in products)
    )
m.balance_eq = pyo.Constraint(blocks, components, rule=balance_rule)

# ========== 4. 暂时手动钉死“方案 1（直接序列）”做验证 ==========
# 所有流股仅正向，且 B->D 不通流
for e in edges:
    for k in components:
        m.FN[e, k].fix(0.0)
for k in components:
    m.FP[('B', 'D'), k].fix(0.0)

# 边界 A->B 放 S1，边界 C->D 放 S2 (Eq. 31)
m.sep_AB = pyo.Constraint(components, rule=lambda m, k: m.FP[('A', 'B'), k] == tau['S1'][k] * m.phi['A', k])
m.sep_CD = pyo.Constraint(components, rule=lambda m, k: m.FP[('C', 'D'), k] == tau['S2'][k] * m.phi['C', k])

# 固定产品出料格：P1在B、P2在D、P3在C
prod_block = {'P1': 'B', 'P2': 'D', 'P3': 'C'}
for b in blocks:
    for p in products:
        if b != prod_block[p]:
            for k in components:
                m.P[b, k, p].fix(0.0)

# 固定结构不需要优化目标，填 0 即可
m.obj = pyo.Objective(expr=0)

# ========== 5. 求解并验证守恒与纯度 ==========
solver = pyo.SolverFactory('appsi_highs')
res = solver.solve(m)
print("Solver status:", res.solver.termination_condition)

print("\n=== 组分物料守恒检查 ===")
for k in components:
    total_in = sum(feed_in.get((b, k), 0.0) for b in blocks)
    total_out = sum(pyo.value(m.P[b, k, p]) for b in blocks for p in products)
    print(f"  {k}: 进料 = {total_in:.2f}, 产品总和 = {total_out:.2f}, 误差 = {abs(total_in - total_out):.2e}")

print("\n=== 产品流量与纯度检查 ===")
for p, b in prod_block.items():
    flows = {k: pyo.value(m.P[b, k, p]) for k in components}
    tot = sum(flows.values())
    purities = {k: f"{flows[k]/tot*100:.2f}%" for k in components}
    print(f"  {p} (Block {b}): 总量 = {tot:.2f} kmol/h | 组成 = {purities}")