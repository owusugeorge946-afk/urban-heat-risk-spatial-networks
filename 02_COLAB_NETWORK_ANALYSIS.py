"""Final manuscript baseline verification and high-HRI connectivity.
Requires the R02C primary node and edge Parquet files. This is a
post-aggregation analysis, not an end-to-end reproduction of every experiment.
Run: python 02_COLAB_NETWORK_ANALYSIS.py --input /path/to/R02C_Baseline_Reconciliation
In Colab mount Drive first. Install numpy pandas pyarrow networkx scipy scikit-learn.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.preprocessing import StandardScaler
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import spsolve
from scipy.stats import spearmanr

EXPECTED = {
    "Accra": (15317, 60093, 51099),
    "Lagos": (15651, 61212, 49667),
    "Abidjan": (8694, 34080, 28176),
    "Freetown": (395, 1445, 1308),
}
FEATURES = ["lst", "ndvi", "ndbi", "hri", "built_pct",
            "vegetation_pct", "water_pct", "bare_pct", "elevation"]

def require(condition, message):
    if not condition:
        raise ValueError(message)

def edge_map(frame, index):
    u = frame.source.astype(str).map(index)
    v = frame.target.astype(str).map(index)
    require(u.notna().all() and v.notna().all(), "Unknown edge endpoint")
    p = np.sort(np.column_stack([u.to_numpy(int), v.to_numpy(int)]), axis=1)
    require((p[:,0] != p[:,1]).all(), "Self loop")
    require(len(np.unique(p, axis=0)) == len(p), "Duplicate edges")
    return {tuple(pair): float(w) for pair, w in zip(p, frame.weight)}

def graph(n, edges):
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_weighted_edges_from((u,v,w) for (u,v),w in edges.items())
    return g

def metrics(g):
    sizes = sorted(map(len, nx.connected_components(g)), reverse=True)
    n = len(g)
    return dict(nodes=n, edges=g.number_of_edges(), components=len(sizes),
                isolates=nx.number_of_isolates(g),
                largest_component_pct=100*sizes[0]/n if n else np.nan,
                pairwise_connectivity=sum(s*(s-1) for s in sizes)/(n*(n-1)) if n>1 else np.nan)

def propagation(g, h, alpha):
    a = nx.to_scipy_sparse_array(g, nodelist=list(range(len(h))),
                                 weight="weight", format="csr", dtype=float)
    s = np.asarray(a.sum(axis=1)).ravel()
    inv = np.divide(1., s, out=np.zeros_like(s), where=s>0)
    p = diags(inv) @ a + diags((s==0).astype(float))
    result = spsolve(eye(len(h), format="csr")-(1-alpha)*p, alpha*h)
    require(np.max(np.abs(result-alpha*h-(1-alpha)*(p@result)))<1e-9,
            "Fixed-point residual exceeds tolerance")
    return result

def run(root, output):
    output.mkdir(parents=True, exist_ok=True)
    summaries, high_rows, prop_rows = [], [], []
    for city, expected in EXPECTED.items():
        n = pd.read_parquet(root/"Nodes"/f"{city}_primary_nodes.parquet")
        c = pd.read_parquet(root/"Edges"/f"{city}_primary_candidate_edges.parquet")
        e = pd.read_parquet(root/"Edges"/f"{city}_primary_retained_edges.parquet")
        require((len(n),len(c),len(e))==expected, f"{city}: benchmark mismatch")
        require(n.node_id.astype(str).is_unique, "Duplicate nodes")
        h = n.hri.to_numpy(float)
        require(np.isfinite(h).all() and ((h>=0)&(h<=1)).all(), "Invalid HRI")
        index = dict(zip(n.node_id.astype(str),range(len(n))))
        candidates = edge_map(c,index)
        retained = edge_map(e,index)
        require(set(retained).issubset(candidates), "Retained edge not in candidate graph")
        # Independently reconstruct queen adjacency from integer grid coordinates.
        cells = list(zip(n.grid_row.astype(int),n.grid_col.astype(int)))
        require(len(set(cells))==len(cells), "Duplicate grid cells")
        loc = {cell:i for i,cell in enumerate(cells)}
        queen = set()
        for i,(r,k) in enumerate(cells):
            for dr,dc in [(0,1),(1,-1),(1,0),(1,1)]:
                j=loc.get((r+dr,k+dc))
                if j is not None: queen.add(tuple(sorted((i,j))))
        require(queen==set(candidates), f"{city}: queen adjacency mismatch")
        x = n[FEATURES].to_numpy(float)
        require(np.isfinite(x).all(), "Nonfinite environmental features")
        x = x[:,np.std(x,axis=0)>1e-10]
        z = StandardScaler().fit_transform(x)
        pairs = np.array(sorted(queen),dtype=int)
        d = np.linalg.norm(z[pairs[:,0]]-z[pairs[:,1]],axis=1)
        sigma = np.median(d[d>0]) if (d>0).any() else 1.
        w = np.exp(-d*d/(2*sigma*sigma))
        rebuilt = {tuple(p):float(v) for p,v in zip(pairs,w) if v>=.05}
        require(set(rebuilt)==set(retained), f"{city}: retained edge set mismatch")
        require(all(abs(rebuilt[k]-retained[k])<1e-9 for k in rebuilt),
                f"{city}: retained weights mismatch")
        g = graph(len(n),retained)
        summaries.append(dict(city=city,candidate_edges=len(c),sigma=sigma,**metrics(g)))
        # P80 uses the empirical 80th percentile; ties at threshold are included.
        for label,t in [("HRI060",.60),("P80",float(np.quantile(h,.8)))]:
            selected=np.flatnonzero(h>=t)
            for model,edges in [("Queen adjacency",{p:1. for p in queen}),
                                ("Retained weighted",retained)]:
                sub=graph(len(n),edges).subgraph(selected)
                high_rows.append(dict(city=city,threshold=label,cutoff=t,model=model,
                                      bridges=len(list(nx.bridges(sub))),
                                      articulation_points=len(list(nx.articulation_points(sub))),
                                      **metrics(sub)))
        for alpha in [.2,.4,.6,.8,1.]:
            hp=propagation(g,h,alpha)
            k=int(np.ceil(.1*len(h)))
            a=set(np.lexsort((np.arange(len(h)),-h))[:k])
            b=set(np.lexsort((np.arange(len(h)),-hp))[:k])
            high0=h>=.6; high1=hp>=.6
            union=(high0|high1).sum()
            prop_rows.append(dict(city=city,alpha=alpha,
                mae=float(np.mean(abs(hp-h))),spearman=float(spearmanr(h,hp).statistic),
                top_decile_overlap_pct=100*len(a&b)/k,
                agreement_pct=100*np.mean(high0==high1),
                high_jaccard=float((high0&high1).sum()/union) if union else np.nan))
            if alpha==.6:
                pd.DataFrame({"node_id":n.node_id,"hri":h,"propagated_hri":hp,
                              "change":hp-h}).to_csv(output/f"{city}_propagation.csv",index=False)
    for name,rows in [("baseline",summaries),("high_HRI",high_rows),("propagation",prop_rows)]:
        pd.DataFrame(rows).to_csv(output/f"{name}.csv",index=False)
    print(pd.DataFrame(summaries).to_string(index=False))
    print("Baseline inputs and retained network checks passed.")
    print("Additional experiments require the original stage scripts and inputs.")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=Path("baseline_verification"))
    args=parser.parse_args()
    run(args.input,args.output)
