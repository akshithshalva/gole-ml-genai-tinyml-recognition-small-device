"""Full-integer TFLite conversion using training images as representative data."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import tensorflow as tf
from src.dataset import load_tables
from src.preprocessing import preprocess_path

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default="data/gole-numerals-dataset")
    ap.add_argument("--model",default="artifacts/model.keras")
    ap.add_argument("--out",default="artifacts/model_int8.tflite")
    ap.add_argument("--representative-count",type=int,default=128)
    a=ap.parse_args()
    root,meta,_=load_tables(a.root)
    df=meta[(meta.script=="gole")&(meta.split=="train")&(meta.condition=="as_captured")]
    paths=[root/f for f in df.file.tolist()[:a.representative_count]]
    model=tf.keras.models.load_model(a.model)
    def representative():
        for p in paths:
            yield [preprocess_path(p)[None,...].astype(np.float32)]
    conv=tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations=[tf.lite.Optimize.DEFAULT]
    conv.representative_dataset=representative
    conv.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type=tf.int8
    conv.inference_output_type=tf.int8
    blob=conv.convert()
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    Path(a.out).write_bytes(blob)
    interpreter=tf.lite.Interpreter(model_content=blob)
    interpreter.allocate_tensors()
    inp=interpreter.get_input_details()[0]; out=interpreter.get_output_details()[0]
    print({"model_bytes":len(blob),"input_dtype":str(inp["dtype"]),
           "output_dtype":str(out["dtype"]),"input_shape":inp["shape"].tolist()})
if __name__=="__main__": main()
