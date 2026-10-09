set -euo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
"$PY" - <<'PY'
import onnxruntime as ort,numpy as np,time,json,pathlib
path='/participant/codex_bb/weights/clf.onnx'
x=np.random.default_rng(42).normal(size=(1,3,126,224)).astype(np.float32)
results={};outputs=[]
for n in [0,1,2,4]:
    opts=ort.SessionOptions()
    if n:
        opts.intra_op_num_threads=n;opts.inter_op_num_threads=1
        opts.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        opts.add_session_config_entry('session.intra_op.allow_spinning','0')
        opts.add_session_config_entry('session.inter_op.allow_spinning','0')
    sess=ort.InferenceSession(path,sess_options=opts,providers=['CPUExecutionProvider'])
    name=sess.get_inputs()[0].name
    for _ in range(5):sess.run(None,{name:x})
    t=time.perf_counter()
    for _ in range(40):out=sess.run(None,{name:x})[0]
    results[str(n or 'default')]=(time.perf_counter()-t)*1000/40
    outputs.append(out)
    del sess
assert all(np.allclose(outputs[0],out,atol=1e-5,rtol=1e-5) for out in outputs)
pathlib.Path('/participant/codex_bb/classifier_thread_bench.json').write_text(json.dumps(results,indent=2))
print('CLASSIFIER_MS_PER_CALL',results,'LOGITS_EQUIVALENT')
PY
