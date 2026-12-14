import networkx as nx
import pyomo.environ as pyo

# ========== 1. 2x2 网格与输入数据 ==========
G = nx.DiGraph()
G.add_edges_from([
    # 水平边 d=1（6 条）
    ('A', 'B', {'d': 1}), ('B', 'C', {'d': 1}),
    ('D', 'E', {'d': 1}), ('E', 'F', {'d': 1}),
    ('G', 'H', {'d': 1}), ('H', 'I', {'d': 1}),
    # 垂直边 d=2（6 条）
    ('A', 'D', {'d': 2}), ('B', 'E', {'d': 2}), ('C', 'F', {'d': 2}),
    ('D', 'G', {'d': 2}), ('E', 'H', {'d': 2}), ('F', 'I', {'d': 2}),
])

blocks = list(G.nodes)
edges = list(G.edges)
components = ['c1', 'c2', 'c3']
products = ['P1', 'P2', 'P3']
seps = ['S1', 'S2']

feed_in = {('A', 'c1'): 40.0, ('A', 'c2'): 30.0, ('A', 'c3'): 30.0}

# 产品要求 (Eq. 9-10)
prod_specs = {
    'P1': {'min_flow': 35.0, 'key': 'c1', 'min_purity': 0.90},
    'P2': {'min_flow': 25.0, 'key': 'c2', 'min_purity': 0.85},
    'P3': {'min_flow': 25.0, 'key': 'c3', 'min_purity': 0.90},
}

# 候选分离器参数与简化线性成本
sep_data = {
    'S1': {'tau': {'c1': 0.95, 'c2': 0.05, 'c3': 0.00}, 'fix_cost': 100.0, 'var_cost': 2.0},
    'S2': {'tau': {'c1': 0.98, 'c2': 0.94, 'c3': 0.05}, 'fix_cost': 110.0, 'var_cost': 1.8},
}

BIG_M = 100.0  # 流量上界 FU

# ========== 2. 建立 Pyomo 模型与决策变量 ==========
m = pyo.ConcreteModel()

# 连续变量
m.FP       = pyo.Var(edges, components, domain=pyo.NonNegativeReals)
m.FN       = pyo.Var(edges, components, domain=pyo.NonNegativeReals)
m.phi      = pyo.Var(blocks, components, domain=pyo.NonNegativeReals)
m.P        = pyo.Var(blocks, components, products, domain=pyo.NonNegativeReals)
m.F_sep_in = pyo.Var(edges, seps, domain=pyo.NonNegativeReals)  # 分离器入口总流量(用于算成本)

# 二元变量 (程序自动决策)
m.z_plus    = pyo.Var(edges, domain=pyo.Binary)             # 1: 正向 u->v, 0: 负向 v->u (Eq. 12)
m.z_sep     = pyo.Var(edges, seps, domain=pyo.Binary)       # 1: 边 e 放分离器 s (Eq. 17)
m.z_prod    = pyo.Var(blocks, products, domain=pyo.Binary)  # 1: 块 b 出产品 p (Eq. 8)
m.z_unres_p = pyo.Var(edges, domain=pyo.Binary)             # 1: 边 e 为活跃正向非受限流
m.z_unres_n = pyo.Var(edges, domain=pyo.Binary)             # 1: 边 e 为活跃负向非受限流

# ========== 3. 物料衡算 (与第二步完全相同) ==========
m.inlet_eq = pyo.Constraint(blocks, components, rule=lambda m, b, k:
    m.phi[b, k] == feed_in.get((b, k), 0.0)
    + sum(m.FP[e, k] for e in G.in_edges(b))
    + sum(m.FN[e, k] for e in G.out_edges(b))
)

m.balance_eq = pyo.Constraint(blocks, components, rule=lambda m, b, k:
    m.phi[b, k] == sum(m.FP[e, k] for e in G.out_edges(b))
    + sum(m.FN[e, k] for e in G.in_edges(b))
    + sum(m.P[b, k, p] for p in products)
)

# ========== 4. 边界流向与类型逻辑约束 ==========
# 全场最多启用 3 台分离器（3 组分分离通常只需 2 台，留 1 台余量）
m.max_seps = pyo.Constraint(expr=sum(m.z_sep[u, v, s] for (u, v) in edges for s in seps) <= 3)

# 每条边最多放 1 台分离器 (Eq. 17)
m.one_sep = pyo.Constraint(edges, rule=lambda m, u, v:
    sum(m.z_sep[u, v, s] for s in seps) <= 1
)

# 非受限流标记与流向、分离器互斥
m.unres_p_dir = pyo.Constraint(edges, rule=lambda m, u, v: m.z_unres_p[u, v] <= m.z_plus[u, v])
m.unres_n_dir = pyo.Constraint(edges, rule=lambda m, u, v: m.z_unres_n[u, v] <= 1 - m.z_plus[u, v])
m.unres_vs_sep = pyo.Constraint(edges, rule=lambda m, u, v:
    m.z_unres_p[u, v] + m.z_unres_n[u, v] <= 1 - sum(m.z_sep[u, v, s] for s in seps)
)

# 流向互斥与流量开关 (Eq. 12)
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

# [初版线性化规则] 每个方块最多 1 条活跃非受限出口(含产品口)
m.one_unres_out = pyo.Constraint(blocks, rule=lambda m, b:
    sum(m.z_unres_p[e] for e in G.out_edges(b))
    + sum(m.z_unres_n[e] for e in G.in_edges(b))
    + sum(m.z_prod[b, p] for p in products) <= 1
)

# ========== 5. 分离切割方程 (Eq. 31-32, Big-M 线性化) ==========
# 若边 (u,v) 放分离器 s 且正向流动: FP[u,v,k] == tau[s,k] * phi[u,k]
m.sep_pos_ub = pyo.Constraint(edges, seps, components, rule=lambda m, u, v, s, k:
    m.FP[u, v, k] - sep_data[s]['tau'][k] * m.phi[u, k] <= BIG_M * (2 - m.z_sep[u, v, s] - m.z_plus[u, v])
)
m.sep_pos_lb = pyo.Constraint(edges, seps, components, rule=lambda m, u, v, s, k:
    m.FP[u, v, k] - sep_data[s]['tau'][k] * m.phi[u, k] >= -BIG_M * (2 - m.z_sep[u, v, s] - m.z_plus[u, v])
)

# 若边 (u,v) 放分离器 s 且负向流动: FN[u,v,k] == tau[s,k] * phi[v,k]
m.sep_neg_ub = pyo.Constraint(edges, seps, components, rule=lambda m, u, v, s, k:
    m.FN[u, v, k] - sep_data[s]['tau'][k] * m.phi[v, k] <= BIG_M * (1 - m.z_sep[u, v, s] + m.z_plus[u, v])
)
m.sep_neg_lb = pyo.Constraint(edges, seps, components, rule=lambda m, u, v, s, k:
    m.FN[u, v, k] - sep_data[s]['tau'][k] * m.phi[v, k] >= -BIG_M * (1 - m.z_sep[u, v, s] + m.z_plus[u, v])
)

# ========== 6. 产品纯度与需求约束 (Eq. 8-10) ==========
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

# ========== 7. 成本计算与目标函数 (简化自 Eq. 33) ==========
m.sep_in_pos = pyo.Constraint(edges, seps, rule=lambda m, u, v, s:
    m.F_sep_in[u, v, s] >= sum(m.phi[u, k] for k in components) - BIG_M * (2 - m.z_sep[u, v, s] - m.z_plus[u, v])
)
m.sep_in_neg = pyo.Constraint(edges, seps, rule=lambda m, u, v, s:
    m.F_sep_in[u, v, s] >= sum(m.phi[v, k] for k in components) - BIG_M * (1 - m.z_sep[u, v, s] + m.z_plus[u, v])
)

m.obj = pyo.Objective(
    expr=sum(
        sep_data[s]['fix_cost'] * m.z_sep[u, v, s] + sep_data[s]['var_cost'] * m.F_sep_in[u, v, s]
        for (u, v) in edges for s in seps
    ) + 0.01 * sum(m.z_unres_p[u, v] + m.z_unres_n[u, v] for (u, v) in edges),
    sense=pyo.minimize
)

# ========== 8. 求解并打印自动选出的流程 ==========
import os, re, time, threading
import matplotlib.pyplot as plt

# ========== 8. 后台求解 + 独立弹窗实时监控（类似 CFD 残差图） ==========
log_path = "highs.log"
if os.path.exists(log_path):
    os.remove(log_path)

solver = pyo.SolverFactory('appsi_highs')
solver.highs_options.update({
    'output_flag': True,
    'log_to_console': False,      # 关闭终端刷屏，保持终端干净
    'log_file': log_path,         # 实时写入日志文件供弹窗读取
    'mip_rel_gap': 0.01,          # 残差(Gap) <= 1% 自动停
    'time_limit': 60.0,           # 最多算 60 秒
    'mip_detect_symmetry': True,  # 自动对称性检测
    'threads': 0,                 # 用满所有 CPU 核心
})

# 在后台线程里跑求解器，主线程留给弹窗刷新
res_box = {}
def run_solver():
    res_box['res'] = solver.solve(m, tee=False)

t_solver = threading.Thread(target=run_solver, daemon=True)
t_solver.start()

# 弹出实时监控窗口
plt.ion()
fig_mon, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
fig_mon.canvas.manager.set_window_title("HiGHS Live Convergence Monitor")

pat = re.compile(
    r"^\s*(?:[A-Za-z]\s+)?(\d+)\s+\d+\s+\d+\s+[\d.]+%\s+"
    r"([+-]?[\d.eE+-]+|-?inf)\s+([+-]?[\d.eE+-]+|-?inf)\s+"
    r"([\d.]+%|Large|inf)\s+.*?([\d.]+)s\s*$"
)

t0 = time.time()
while t_solver.is_alive():
    ts, bounds, sols, gaps, t_gaps = [], [], [], [], []
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                mt = pat.match(line)
                if mt:
                    _, b_str, s_str, g_str, tm_str = mt.groups()
                    tm = float(tm_str)
                    if b_str not in ('inf', '-inf') and s_str not in ('inf', '-inf'):
                        ts.append(tm)
                        bounds.append(float(b_str))
                        sols.append(float(s_str))
                    if g_str.endswith('%'):
                        t_gaps.append(tm)
                        gaps.append(float(g_str[:-1]))

    elapsed = time.time() - t0
    ax1.clear(); ax2.clear()

    # 左图：上下界收敛曲线
    if ts:
        ax1.plot(ts, sols, 'o-', color='#d62728', label='BestSol (Current Best)')
        ax1.plot(ts, bounds, 's--', color='#1f77b4', label='BestBound (Lower Bound)')
        ax1.legend(loc='best')
    ax1.set_title("Objective Convergence")
    ax1.set_xlabel("Time (s)"); ax1.set_ylabel("Total Cost"); ax1.grid(True, alpha=0.3)

    # 右图：MIP Gap 残差曲线
    if t_gaps:
        ax2.plot(t_gaps, gaps, 'o-', color='#ff7f0e', label='MIP Gap (%)')
        ax2.axhline(1.0, color='#2ca02c', linestyle='--', label='Target (1%)')
        ax2.legend(loc='best')
    ax2.set_title("MIP Gap (Residual)")
    ax2.set_xlabel("Time (s)"); ax2.set_ylabel("Gap (%)"); ax2.grid(True, alpha=0.3)

    status_txt = (f"BestSol={sols[-1]:.2f} | BestBound={bounds[-1]:.2f} | Gap={gaps[-1]:.2f}%"
                  if t_gaps and sols else "Searching first feasible solution...")
    fig_mon.suptitle(f"Solving... ({elapsed:.1f}s) | {status_txt}", fontsize=10, fontweight='bold')
    fig_mon.canvas.draw_idle()
    plt.pause(0.3)  # 每 0.3 秒刷新一次画面

t_solver.join()
res = res_box['res']
fig_mon.suptitle(f"Finished! Status: {res.solver.termination_condition} | Cost = {pyo.value(m.obj):.2f}",
                 fontsize=10, fontweight='bold', color='#2ca02c')
plt.ioff()
print("Solver status:", res.solver.termination_condition)
print(f"Optimal Total Cost = {pyo.value(m.obj):.2f}\n")

print("=== 选中的分离设备 ===")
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

import matplotlib.pyplot as plt

# ========== 9. 用 NetworkX 还原活跃流程图 (对应论文 Fig. 8) ==========
G_flow = nx.DiGraph()

# 固定 2x2 方块坐标 + 外围进料/产品位置，保证图面整齐不重叠
pos = {
    'Feed': (-0.9, 2.0),
    'A': (0.0, 2.0), 'B': (1.5, 2.0), 'C': (3.0, 2.0),
    'D': (0.0, 1.0), 'E': (1.5, 1.0), 'F': (3.0, 1.0),
    'G': (0.0, 0.0), 'H': (1.5, 0.0), 'I': (3.0, 0.0),
}
prod_offset = {
    'A': (0.0, 2.65), 'B': (1.5, 2.65), 'C': (3.95, 2.0),
    'D': (-0.95, 1.0), 'E': (1.5, 1.65), 'F': (3.95, 1.0),
    'G': (0.0, -0.65), 'H': (1.5, -0.65), 'I': (3.95, 0.0),
}
# 添加进料边
G_flow.add_edge('Feed', 'A', label=f"Feed\n{sum(feed_in.values()):.1f}", kind='feed')

# 添加活跃块间流股（区分半受限分离边 vs 非受限边）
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

# 添加活跃产品节点与边
for p in products:
    for b in blocks:
        if pyo.value(m.z_prod[b, p]) > 0.5:
            tot = sum(pyo.value(m.P[b, k, p]) for k in components)
            key = prod_specs[p]['key']
            pur = pyo.value(m.P[b, key, p]) / tot * 100
            p_node = f"{p}\n({key}:{pur:.1f}%)"
            pos[p_node] = prod_offset[b]
            G_flow.add_edge(b, p_node, label=f"{tot:.1f}", kind='prod')

# 连通性自动校验：确认进料能到达每一个产品
print("\n=== NetworkX 连通性检查 ===")
for node in G_flow.nodes:
    if node.startswith('P'):
        ok = nx.has_path(G_flow, 'Feed', node)
        print(f"  Feed -> {node.splitlines()[0]} 连通: {ok}")

# ========== 10. 绘图 ==========
fig, ax = plt.subplots(figsize=(8, 4.8))
node_colors = [
    
    '#a8e6cf' if n == 'Feed' else '#ffd3b6' if n.startswith('P') else '#dcedc1'
    for n in G_flow.nodes
]
nx.draw_networkx_nodes(G_flow, pos, node_color=node_colors, node_size=2200, edgecolors='#333333', ax=ax)
nx.draw_networkx_labels(G_flow, pos, font_size=9, font_weight='bold', ax=ax)

# 分类型画边：蓝色粗实线=分离器，灰色虚线=非受限流，绿色=进料，橙色=产品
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
        width=width, arrows=True, arrowsize=18, node_size=2200, ax=ax
    )

edge_labels = {(u, v): d['label'] for u, v, d in G_flow.edges(data=True)}
nx.draw_networkx_edge_labels(G_flow, pos, edge_labels=edge_labels, font_size=8, ax=ax)

ax.set_title(f"3x3 Block Superstructure Optimal Flowsheet (Total Cost = {pyo.value(m.obj):.2f})")
ax.axis('off')
plt.tight_layout()
plt.show()