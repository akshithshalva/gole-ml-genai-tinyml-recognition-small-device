"""Float-model evaluation with greedy CTC decoding and per-condition exact match."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from src.dataset import load_tables
from src.preprocessing import preprocess_path
from src.model import VerticalMeanPooling

def decode(probs, vocab):
    ids=np.argmax(probs,axis=-1)
    blank=len(vocab)
    out=[]
    for row in ids:
        seq=[]; prev=None
        for k in row:
            k=int(k)
            if k != blank and k != prev: seq.append(k)
            prev=k
        out.append(" ".join(vocab[i] for i in seq))
    return out
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default="data/gole-numerals-dataset")
    ap.add_argument("--model",default="artifacts/model.keras")
    ap.add_argument("--vocab",default="artifacts/vocab.json")
    ap.add_argument("--out",default="results/evaluation.json")
    a=ap.parse_args()
    root,meta,labels=load_tables(a.root)
    v=json.loads(Path(a.vocab).read_text())["token_to_id"]
    id_to_token={int(i):t for t,i in v.items()}
    m=tf.keras.models.load_model(
        a.model,
        custom_objects={
            "VerticalMeanPooling": VerticalMeanPooling,
            "GoleTinyML>VerticalMeanPooling": VerticalMeanPooling
        },
        compile=False
    )
    df=meta[(meta.script=="gole") & (meta.split=="test")].merge(
        labels[["row_id","gole_glyphs"]],on="row_id")
    records=[]
    for r in df.itertuples():
        x=preprocess_path(root/r.file)[None,...]
        pred=decode(m.predict(x,verbose=0),id_to_token)[0]
        truth=" ".join(str(r.gole_glyphs).replace("|"," ").split())
        records.append({"row_id":r.row_id,"condition":r.condition,
                        "truth_tokens":truth,"pred_tokens":pred,
                        "exact_match":pred==truth})
    res=pd.DataFrame(records)
    summary={"overall_exact_match":float(res.exact_match.mean()),
             "n_images":int(len(res)),
             "by_condition":{str(k):float(g.exact_match.mean())
                             for k,g in res.groupby("condition")}}
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    Path(a.out).write_text(json.dumps({"status":"host_float_evaluation",
                                      "summary":summary,
                                      "records":records},indent=2))
    print(json.dumps(summary,indent=2))
if __name__=="__main__": main()
