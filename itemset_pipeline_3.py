# -*- coding: utf-8 -*-
"""
Specialty-aware itemset mining for prescription fraud screening.

Stages
  1) extract()      Oracle -> parquet (one row per prescription x item, ATC4 level)
  2) mine_spec()    per specialty: pair counts, lift / PMI / NPMI (sparse matrix, no support threshold)
  3) concentration  who prescribes / dispenses each unusual pair (doctors, pharmacies, patients)
  4) flags          prescription-level features from the unusual pairs
  5) triples        optional FP-Growth for 3-4 item sets on selected specialties only

Pair/item counts are ADDITIVE: they can be computed per month / province / day and summed.
"""
import itertools
import numpy as np
import pandas as pd
from scipy import sparse


# --------------------------------------------------------------------------
# 0) CONFIG  (starting values -- calibrate with inspectors' feedback)
# --------------------------------------------------------------------------
CFG = dict(
    min_count=5,          # absolute count of prescriptions for a pair (NOT a fraction)
    min_spec_tx=1000,     # specialties smaller than this are merged into their specialty group# it was 2000 initially
    k_smooth=5,           # additive smoothing for lift
    cand_lift_s=3.0,      # candidate pair: smoothed lift >= this
    cand_npmi=0.3,        # ... and NPMI >= this
    dir_alpha=50,         # Dirichlet smoothing for P(item | specialty)
    min_item_global=100,  # items rarer than this globally are ignored in specialty-ratio# it was 200 initially
    max_items_per_rx=25,  # prescriptions with more distinct items are skipped for pairs
)

# --------------------------------------------------------------------------
# 1) EXTRACTION
# --------------------------------------------------------------------------
# item = ATC level 4 (SUBCODE3); fallback = ingredient name; last resort = drug code
# فقط داروهای داروی طبقه بندی استاندارد، دارای مبلغ استخراج می شود و ست سرم و آب مقطر لحاظ نمی شود
SQL_EXTRACT = """
SELECT 
       f.dblink_id                                        AS prov,
       f.cust_no                                          AS pharm,
       f.requestid                                        AS rx,
       f.docid                                            AS doc,
       f.doc_spec                                         AS spec,
       f.patientid                                        AS patient,
       atc4_final                                         AS item
FROM   BI_HIS_RM_ADMIN.FCT_REQUEST_DRUG f
INNER JOIN BI_HIS_RM_ADMIN.DIM_ATC_DRUG_MAP d ON d.drugcode = f.drugcode
WHERE  
  nvl(f.is_note_patient, 0) + nvl(f.subsidyprice, 0) >0
  and d.atc4_final is NOT null
  AND f.drugcode not in('66661', '01311')
  AND f.regdate >= :d1          -- table is partitioned on REGDATE: plain range, NO functions on the column
  AND f.regdate <  :d2
  AND (:prov IS NULL OR f.dblink_id = :prov)
"""


def extract(conn, d1, d2, out_dir, prov=None, batch=200_000):
    """Stream [d1, d2) from Oracle into a parquet dataset partitioned by specialty.
    conn : oracledb connection;  d1/d2 : datetime.datetime, d2 exclusive.
    Esfand 1404 = d1 2026-02-19, d2 2026-03-20."""
    import pyarrow as pa, pyarrow.parquet as pq
    cur = conn.cursor()
    cur.arraysize = 50_000
    cur.execute(SQL_EXTRACT, dict(d1=d1, d2=d2, prov=prov))
    cols = [c[0].lower() for c in cur.description]
    while True:
        rows = cur.fetchmany(batch)
        if not rows:
            break
        df = pd.DataFrame(rows, columns=cols)
        df["tx"] = df["prov"].astype(str) + "|" + df["pharm"].astype(str) + "|" + df["rx"].astype(str)
        df["item"] = df["item"].fillna("D:?")
        pq.write_to_dataset(pa.Table.from_pandas(df, preserve_index=False),
                            root_path=out_dir, partition_cols=["spec"])


def extract_days(conn, d1, d2, out_root, prov=None, step_days=1):
    """Same as extract() but one query per day (or per N days): each query touches only its own
    partition(s), uses little memory, and can be run by parallel workers or resumed after a failure."""
    import datetime as dt, os
    d = d1
    while d < d2:
        e = min(d + dt.timedelta(days=step_days), d2)
        out = os.path.join(out_root, d.strftime("%Y%m%d"))
        if not os.path.exists(out):                      # resume: skip chunks already done
            extract(conn, d, e, out, prov=prov)
        d = e


# --------------------------------------------------------------------------
# 2) MATRIX + PAIR METRICS
# --------------------------------------------------------------------------
def build_matrix(df):
    """df columns: tx, item, doc, pharm, patient.  Returns CSR (tx x item), item names, tx metadata."""
    df = df.drop_duplicates(["tx", "item"])
    n_items = df.groupby("tx")["item"].transform("size")
    df = df[n_items <= CFG["max_items_per_rx"]]
    tx_codes, tx_uni = pd.factorize(df["tx"])
    it_codes, it_uni = pd.factorize(df["item"])
    X = sparse.csr_matrix((np.ones(len(df), dtype=np.int32), (tx_codes, it_codes)),
                          shape=(len(tx_uni), len(it_uni)))
    _, first = np.unique(tx_codes, return_index=True)          # one metadata row per tx, aligned with X rows
    meta = df.iloc[first][["doc", "pharm", "patient"]].reset_index(drop=True)
    meta.insert(0, "tx", np.asarray(tx_uni))
    for c in ("doc", "pharm", "patient"):
        meta[c + "_code"], _ = pd.factorize(meta[c])
    return X, np.asarray(it_uni), meta


def pair_table(X, items, min_count=None, k=None):
    """All item pairs with count >= min_count and their lift / PMI / NPMI (sparse co-occurrence)."""
    min_count = min_count or CFG["min_count"]
    k = k or CFG["k_smooth"]
    n = X.shape[0]
    item_cnt = np.asarray(X.sum(axis=0)).ravel()
    C = (X.T @ X).tocoo()
    m = (C.row < C.col) & (C.data >= min_count)
    a, b, ab = C.row[m], C.col[m], C.data[m].astype(float)
    exp = item_cnt[a] * item_cnt[b] / n
    p_ab = ab / n
    lift = ab / exp
    pmi = np.log2(lift)
    with np.errstate(divide="ignore", invalid="ignore"):
        npmi = np.where(p_ab < 1, pmi / -np.log2(p_ab), 1.0)
    out = pd.DataFrame(dict(a=a, b=b, item_a=items[a], item_b=items[b],
                            n_tx=n, c_a=item_cnt[a], c_b=item_cnt[b], c_ab=ab.astype(int),
                            support=p_ab, lift=lift, lift_s=(ab + k) / (exp + k),
                            pmi=pmi, npmi=npmi))
    return out


def concentration(X, meta, cand):
    """For each candidate pair: how many doctors / pharmacies / patients, and the dominant ones."""
    Xc = X.tocsc()
    rows_per_pair, res = [], []
    for a, b in zip(cand["a"].values, cand["b"].values):
        ra = Xc.indices[Xc.indptr[a]:Xc.indptr[a + 1]]
        rb = Xc.indices[Xc.indptr[b]:Xc.indptr[b + 1]]
        rows = np.intersect1d(ra, rb, assume_unique=True)
        rows_per_pair.append(rows)
        d = meta["doc_code"].values[rows]
        p = meta["pharm_code"].values[rows]
        pt = meta["patient_code"].values[rows]
        du, dc = np.unique(d, return_counts=True)
        pu, pc = np.unique(p, return_counts=True)
        res.append(dict(n_doc=len(du), n_pharm=len(pu), n_patient=len(np.unique(pt)),
                        top_doc=meta["doc"].values[rows[np.where(d == du[dc.argmax()])[0][0]]],
                        top_doc_share=dc.max() / len(rows),
                        top_pharm=meta["pharm"].values[rows[np.where(p == pu[pc.argmax()])[0][0]]],
                        top_pharm_share=pc.max() / len(rows),
                        hhi_pharm=float(((pc / len(rows)) ** 2).sum())))
    return pd.concat([cand.reset_index(drop=True), pd.DataFrame(res)], axis=1), rows_per_pair


def mine_spec(df_spec, spec_label):
    """Full pipeline for ONE specialty bucket. df_spec columns: tx, item, doc, pharm, patient."""
    X, items, meta = build_matrix(df_spec)
    pairs = pair_table(X, items)
    cand = pairs[(pairs.lift_s >= CFG["cand_lift_s"]) & (pairs.npmi >= CFG["cand_npmi"])].copy()
    if cand.empty:
        return (pairs.assign(spec=spec_label).iloc[0:0],
                pd.DataFrame(dict(tx=meta["tx"].values, spec=spec_label, max_npmi=0.0, n_rare_pairs=0)), meta)
    cand, rows_per_pair = concentration(X, meta, cand)
    cand["spec"] = spec_label
    tx_max = np.zeros(X.shape[0])
    tx_n = np.zeros(X.shape[0], dtype=int)
    for rows, s in zip(rows_per_pair, cand["npmi"].values):
        tx_max[rows] = np.maximum(tx_max[rows], s)
        tx_n[rows] += 1
    flags = pd.DataFrame(dict(tx=meta["tx"].values, spec=spec_label, max_npmi=tx_max, n_rare_pairs=tx_n))
    return cand, flags, meta


# --------------------------------------------------------------------------
# 3) SPECIALTY HANDLING
# تخصص هایی که کمتر از یک مقدار آستانه نسخه یکتا دارند در گروه تخصص ادغام می شوند.
#  این کار باعث می شود که جفت های غیرعادی در تخصص های کوچک به دلیل کمبود داده از دست نروند.
# --------------------------------------------------------------------------
def spec_buckets(df, spec_to_group):
    """Merge small specialties into their specialty group so that every bucket has enough data."""
    n = df.groupby("spec")["tx"].nunique()
    big = set(n[n >= CFG["min_spec_tx"]].index)
    return df["spec"].where(df["spec"].isin(big), "GRP:" + df["spec"].map(spec_to_group).fillna("?"))


def item_spec_ratio(df):
    """P(item | specialty) / P(item overall), Dirichlet-smoothed. << 1 means: unusual for this specialty."""
    d = df.drop_duplicates(["tx", "item"])
    n_tx = d["tx"].nunique()
    g = d.groupby("item")["tx"].nunique().rename("c_glob")
    s = d.groupby(["bucket", "item"])["tx"].nunique().rename("c_spec").reset_index()
    ns = d.groupby("bucket")["tx"].nunique().rename("n_spec")
    s = s.join(g, on="item").join(ns, on="bucket")
    s["p_glob"] = s["c_glob"] / n_tx
    a = CFG["dir_alpha"]
    s["p_spec"] = (s["c_spec"] + a * s["p_glob"]) / (s["n_spec"] + a)
    s["ratio"] = s["p_spec"] / s["p_glob"]
    return s[s["c_glob"] >= CFG["min_item_global"]]


# --------------------------------------------------------------------------
# 4) OPTIONAL: 3-4 item sets (only for selected specialties, absolute min count)
# --------------------------------------------------------------------------
def triples_fpgrowth(df_spec, min_count=15, max_len=3):
    from mlxtend.frequent_patterns import fpgrowth
    X, items, _ = build_matrix(df_spec)
    keep = np.asarray(X.sum(axis=0)).ravel() >= min_count          # prune rare items first
    Xk = X[:, keep]
    dfb = pd.DataFrame.sparse.from_spmatrix(Xk.astype(bool), columns=items[keep])
    fi = fpgrowth(dfb, min_support=min_count / X.shape[0], use_colnames=True, max_len=max_len)
    return fi[fi["itemsets"].map(len) >= 3]


# --------------------------------------------------------------------------
# 5) DRIVER
# --------------------------------------------------------------------------
def run(df, spec_to_group):
    """df columns: tx, item, spec, doc, pharm, patient  ->  (pairs_table, prescription_flags, spec_ratio)"""
    df = df.copy()
    df["bucket"] = spec_buckets(df, spec_to_group)
    ratio = item_spec_ratio(df)
    all_pairs, all_flags = [], []
    for bucket, g in df.groupby("bucket"):
        cand, flags, _ = mine_spec(g, bucket)
        all_pairs.append(cand); all_flags.append(flags)
    all_pairs = [p for p in all_pairs if len(p)]
    flags = pd.concat(all_flags, ignore_index=True)
    if not all_pairs:
        return pd.DataFrame(), flags, ratio
    pairs = pd.concat(all_pairs, ignore_index=True)
    pairs["concentrated"] = ((pairs.top_pharm_share >= 0.8) | (pairs.top_doc_share >= 0.8)) & (pairs.n_doc <= 5)
    return pairs.sort_values(["concentrated", "npmi", "c_ab"], ascending=False), flags, ratio


# --------------------------------------------------------------------------
# DEMO with synthetic data (python itemset_pipeline.py)
# --------------------------------------------------------------------------
def _demo():
    rng = np.random.default_rng(0)
    specs = {"00100": 0.55, "00200": 0.2, "00300": 0.15, "00400": 0.1}
    n_items = 300
    rows, tx = [], 0
    spec_pool = {s: rng.choice(280, 60, replace=False) for s in specs}   # I290/I291 are NOT normal for any specialty
    docs = {s: [f"{s}-D{i}" for i in range(40)] for s in specs}
    for _ in range(60_000):
        s = rng.choice(list(specs), p=list(specs.values()))
        k = rng.integers(1, 6)
        its = rng.choice(spec_pool[s], k, replace=False)
        d = rng.choice(docs[s]); ph = f"P{rng.integers(0, 80)}"; pt = f"PT{rng.integers(0, 40_000)}"
        for i in its:
            rows.append((f"tx{tx}", f"I{i}", s, d, ph, pt))
        tx += 1
    # injected pattern: GP doctor "00100-D7" + pharmacy P77, rare drugs I290 + I291 always together
    for j in range(60):
        for i in ("I290", "I291"):
            rows.append((f"tx{tx}", i, "00100", "00100-D7", "P77", f"PT{50_000 + j % 12}"))
        tx += 1
    df = pd.DataFrame(rows, columns=["tx", "item", "spec", "doc", "pharm", "patient"])
    pairs, flags, ratio = run(df, {s: "G1" for s in specs})
    print(pairs.head(5)[["spec", "item_a", "item_b", "c_ab", "lift_s", "npmi", "n_doc", "n_pharm",
                         "top_doc", "top_doc_share", "top_pharm", "concentrated"]].to_string())
    print("flagged prescriptions:", (flags.max_npmi > 0).sum(), "of", len(flags))



if __name__ == "__main__":
    _demo()
