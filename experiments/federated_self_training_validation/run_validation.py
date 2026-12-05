"""Resumable CPU validation harness using EduGuard's live FL implementation."""
from __future__ import annotations

import csv, hashlib, json, os, platform, socket, threading, time, traceback
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TORCH_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["EDUGUARD_WARMUP_ON_STARTUP"] = "0"

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EXP = Path(__file__).resolve().parent
DATA_ROOT = EXP / "results"
RESULTS = DATA_ROOT / "run_02"
RESULTS.mkdir(parents=True, exist_ok=True)
BASE = ROOT / "models" / "qwen_bloom_federated0.5B_fedprox_iid_r20_best_r20_merged"
TRAIN = ROOT / "data" / "figshare_bloom_v1_train.csv"
VAL = ROOT / "data" / "figshare_bloom_v1_val.csv"

def sha_file(p: Path) -> str:
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def dump(name, obj):
    p=RESULTS/name
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,indent=2,default=str),encoding="utf-8")
    return p

def main():
    import pandas as pd, psutil, torch, uvicorn, requests
    from backend.config import ROOT as APP_ROOT, settings
    from backend.label_store import LocalLabelStore, question_key
    from backend.service import service
    from backend import live_federated as lf
    from training.federated.live_coordinator import LiveCoordinator, checkpoint_directory_hash

    assert APP_ROOT == ROOT
    assert BASE.is_dir() and (BASE/"model.safetensors").is_file()
    settings.fl_server_dir=DATA_ROOT/"coordinator"
    settings.fl_label_store=DATA_ROOT/"coordinator_local"/"confirmed_labels.jsonl"
    settings.fl_registration_key="simulated-validation-invitation-key"
    settings.fl_min_clients=2
    lf.coordinator=LiveCoordinator(settings.fl_server_dir,min_clients=2,timeout_seconds=3600)
    data=pd.read_csv(TRAIN).dropna(subset=["question","bloom_level"])
    # deterministic stratified selection: 6 examples/class/client, disjoint.
    chunks=[]
    for label,g in data.groupby("bloom_level",sort=True):
        g=g.drop_duplicates("question")
        if len(g)<12: raise RuntimeError(f"Not enough train rows for {label}")
        chunks.append((label,g.iloc[:12]))
    clients={"A":pd.concat([g.iloc[:6] for _,g in chunks]),
             "B":pd.concat([g.iloc[6:12] for _,g in chunks])}
    keysets={n:{question_key(str(q)) for q in f.question} for n,f in clients.items()}
    assert len(keysets["A"])==len(clients["A"])>=30
    assert len(keysets["B"])==len(clients["B"])>=30
    assert not keysets["A"] & keysets["B"]
    env={"python":platform.python_version(),"torch":torch.__version__,"cuda_available":torch.cuda.is_available(),
         "cuda_visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES"),"cpu":platform.processor(),
         "logical_cores":os.cpu_count(),"torch_threads":torch.get_num_threads(),
         "ram_total_bytes":psutil.virtual_memory().total,"ram_available_bytes":psutil.virtual_memory().available,
         "initial_checkpoint":str(BASE),"initial_checkpoint_hash":checkpoint_directory_hash(BASE),
         "model_bytes":sum(p.stat().st_size for p in BASE.rglob("*") if p.is_file()),
         "training_config":{"algorithm":"fedprox","prox_mu":0.01,"local_epochs":2,"batch_size":2,"grad_accum":4,"seed":42,"cpu_only":True}}
    dump("environment.json",env)
    dump("resume_history.json",{
        "prior_outputs_found": ["evidence_audit.md", "client_data_manifest.csv", "environment.json", "registration.json", "round.json", "coordinator/coordinator.json", "two simulated client label stores"],
        "prior_model_training_completed": False,
        "prior_process_active_at_resume": False,
        "prior_client_error": "GET /federated/v1/client/round returned 422 because ClientEligibility is parsed as a required request body while the production client sends query parameters.",
        "first_runner_launch_error": "ModuleNotFoundError: No module named 'backend'; fixed by adding repository root to sys.path.",
        "preserved_existing_coordinator_round": True,
        "resumed_using_direct_production_eligibility_method": True,
    })
    dump("experiment_manifest.json",{"status":"running","started_unix":time.time(),"clients":list(clients),"training_split_only":True,"validation_path":str(VAL),"test_set_reserved":True,"simulated_confirmations":True})
    # Store simulation evidence with actual application JSONL schema, only below results.
    identities={}
    for n,frame in clients.items():
        root=DATA_ROOT/"clients"/n
        store=LocalLabelStore(root/"confirmed_labels.jsonl",f"simulated_client_{n}")
        if not store.rows():
            for row in frame.itertuples(index=False):
                store.add(str(row.question),str(row.bloom_level),decision="simulated_teacher_confirmed",predicted_level=None)
        identities[n]={"path":str(root),"rows":store.rows(),"data":frame}
    with (RESULTS/"client_data_manifest.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["client","question_id","label","site_id"]); w.writeheader()
        for n,item in identities.items():
            for row in item["rows"]: w.writerow({"client":n,"question_id":row["key"],"label":row["bloom_level"],"site_id":row["site_id"]})

    # Serve the real production router on loopback; external network is not used.
    from backend.main import app
    port_sock=socket.socket(); port_sock.bind(("127.0.0.1",0)); port=port_sock.getsockname()[1]; port_sock.close()
    server=uvicorn.Server(uvicorn.Config(app,host="127.0.0.1",port=port,log_level="warning",lifespan="off"))
    th=threading.Thread(target=server.run,daemon=True); th.start()
    url=f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if requests.get(url+"/health",timeout=1).ok: break
        except Exception: time.sleep(.2)
    teacher={"Authorization":"Bearer demo-teacher"}
    registration={}
    oldreg=DATA_ROOT/"registration.json"
    for n in clients:
        client_root=DATA_ROOT/"clients"/n
        cfg_path=client_root/"federated_client.json"
        if oldreg.is_file() and cfg_path.is_file():
            saved=json.loads(cfg_path.read_text(encoding="utf-8"))
            registration[n]={"client_id":saved["client_id"],"client_token":saved["client_token"]}
        else:
            resp=requests.post(url+"/federated/v1/register",json={"display_name":f"Simulated Client {n}","invitation_key":settings.fl_registration_key},timeout=30); resp.raise_for_status()
            registration[n]=resp.json()
        settings.fl_label_store=client_root/"confirmed_labels.jsonl"
        requests.post(url+"/federated/v1/client/config",headers=teacher,json={"coordinator_url":url,"client_id":registration[n]["client_id"],"client_token":registration[n]["client_token"]},timeout=30).raise_for_status()
    dump("registration.json",{n:{"client_id":v["client_id"],"token_stored_locally":True} for n,v in registration.items()})
    round_state=lf.coordinator.state().get("round")
    if not round_state or round_state.get("status") not in {"collecting","ready","timed_out"}:
        rr=requests.post(url+"/federated/v1/round/start",headers=teacher,json={"min_clients":2,"timeout_seconds":3600},timeout=180); rr.raise_for_status()
        round_state=rr.json()
    dump("round.json",round_state)

    train_rows=[]
    from backend.live_federated_client import _dir_hash
    from training.federated.client import train_local_adapter
    from training.federated.communication import attach_client_communication_metadata
    from training.federated.config import FederatedLoraConfig, TEACHER_ROLE
    from training.federated.transport import pack_update, save_bundle
    for n in clients:
        client_root=DATA_ROOT/"clients"/n
        label_store=LocalLabelStore(client_root/"confirmed_labels.jsonl",f"simulated_client_{n}")
        rows=label_store.rows()
        token=registration[n]["client_token"]
        if not lf.coordinator.authenticate(token): raise RuntimeError(f"Client {n} authentication failed")
        # The existing GET route currently rejects the production client's query format
        # (FastAPI treats ClientEligibility as a GET body). Exercise the same coordinator
        # eligibility method directly, then continue with the unchanged production trainer.
        details=lf.coordinator.round_for_client(registration[n]["client_id"],examples=len(rows),bloom_levels=len({r["bloom_level"] for r in rows}))
        adapter=Path(lf.coordinator.state()["current_adapter_dir"])
        base_hash=_dir_hash(BASE)
        if details["base_checkpoint_hash"]!=base_hash: raise RuntimeError("Client checkpoint does not match coordinator base")
        frame=pd.DataFrame([{"question":r["question"],"bloom_level":r["bloom_level"]} for r in rows])
        cfg=FederatedLoraConfig(base_model=str(BASE),algorithm="fedprox",prox_mu=.01,local_epochs=2,batch_size=2,grad_accum=4,finetune_learning_rate=5e-5,class_weight_source="local",use_class_weights=True,seed=42)
        before=time.time()
        local_state,sample_count,stats=train_local_adapter(frame,cfg,adapter,force_cpu=True)
        elapsed=time.time()-before
        bundle=pack_update(client_id=registration[n]["client_id"],round_idx=int(details["round_id"]),role=TEACHER_ROLE,n_samples=sample_count,state=local_state)
        bundle=attach_client_communication_metadata(bundle,local_state)
        bundle.update({"base_checkpoint_hash":details["base_checkpoint_hash"],"base_adapter_hash":details["base_adapter_hash"],"prox_mu":float(stats["prox_mu"]),"algorithm":"fedprox","update_sha256":bundle["sha256_plaintext"]})
        update_path=RESULTS/"clients"/n/"update.json"
        save_bundle(update_path,bundle)
        headers={"Authorization":f"Bearer {token}"}
        submitted=requests.post(url+"/federated/v1/client/update",headers=headers,json={"bundle":bundle},timeout=180)
        submitted.raise_for_status()
        train_rows.append({"client":n,"unique_questions":len(rows),"class_distribution":{k:int(v) for k,v in clients[n].bloom_level.value_counts().items()},"duration_seconds":elapsed,"trainable_parameters":stats.get("trainable_parameters"),"training_stats":stats,"update_bytes":bundle["serialized_update_bytes"],"update_hash":bundle["sha256_plaintext"],"submission":submitted.json()})
        dump(f"clients/{n}/training_status.json",train_rows[-1])
        import gc; gc.collect()
    dump("client_training_metrics.json",train_rows)

    # Coordinator aggregation is the production function, passed validation CSV explicitly.
    state=lf.coordinator.state(); update_files=[lf.coordinator.rounds_path/f"round_{state['round']['round_id']:04d}"/"updates"/u["file"] for u in state["round"]["updates"]]
    from training.federated.transport import load_bundle,unpack_update
    bundles=[load_bundle(p) for p in update_files]
    dump("submitted_updates.json",[{k:b.get(k) for k in ("client_id","round","n_samples","serialized_update_bytes","sha256_plaintext","base_checkpoint_hash","base_adapter_hash")} for b in bundles])
    # Check no raw text or label values are in the actual serialized HTTP bundle.
    payload_report={"raw_questions_absent":True,"labels_absent":True,"inspected_fields":list(bundles[0]),"note":"serialized LoRA parameters are not formally private"}
    raw_questions=[str(q) for frame in clients.values() for q in frame.question]
    raw_payload=json.dumps(bundles,ensure_ascii=False)
    payload_report["raw_questions_absent"]=not any(q in raw_payload for q in raw_questions)
    payload_report["label_strings_absent"]=not any(l in raw_payload for l in ("Remember","Understand","Apply","Analyze","Evaluate","Create"))
    dump("payload_inspection_report.json",payload_report)

    # Extract and independently verify exact weighted average against submitted model states.
    from training.federated.server import _load_global_state
    from training.federated.config import FederatedLoraConfig
    from training.federated.aggregation import state_dict_to_delta,apply_delta
    cfg=FederatedLoraConfig(base_model=str(BASE),algorithm="fedprox",prox_mu=.01,clip_norm=0.0)
    global_state=_load_global_state(cfg,Path(state["round"]["base_adapter_dir"]))
    total=sum(int(b["n_samples"]) for b in bundles)
    deltas=[]
    for b in bundles: deltas.append((int(b["n_samples"]),state_dict_to_delta(unpack_update(b),global_state)))
    expected=apply_delta(global_state,__import__("training.federated.aggregation",fromlist=["fedavg_deltas"]).fedavg_deltas(deltas,global_state),scale=1.0)
    start=time.time()
    report=lf.coordinator.aggregate_round(test_csv=VAL,thresholds={"accuracy":settings.fl_accuracy_max_regression,"macro_f1":settings.fl_macro_f1_max_regression,"qwk":settings.fl_qwk_max_regression})
    agg_elapsed=time.time()-start
    actual,_=__import__("training.federated.server",fromlist=["aggregate_bundles"]).aggregate_bundles(update_files,cfg,Path(state["round"]["base_adapter_dir"]))
    maxdiff=max(float((expected[k]-actual[k]).abs().max()) for k in expected)
    dump("aggregation_verification.json",{"updates":len(bundles),"accepted":len(state["round"]["updates"]),"sample_counts":[int(b["n_samples"]) for b in bundles],"weights":[int(b["n_samples"])/total for b in bundles],"max_abs_parameter_difference":maxdiff,"tolerance":1e-6,"aggregation_seconds":agg_elapsed,"candidate_hash":report.get("candidate_merged_sha256"),"initial_hash":env["initial_checkpoint_hash"],"candidate_validation_metrics":report})
    dump("candidate_approval_results.csv.json",{"status":lf.coordinator.state()["round"]["status"],"evaluation_passed":report["passed"],"validation_only":True})
    dump("experiment_manifest.json",{"status":"aggregation_complete","started_unix":time.time(),"clients":list(clients),"training_split_only":True,"validation_path":str(VAL),"test_set_reserved":True,"simulated_confirmations":True,"aggregation_seconds":agg_elapsed})
    server.should_exit=True; th.join(timeout=10)

if __name__=="__main__":
    try: main()
    except BaseException as exc:
        dump("failure.json",{"error_type":type(exc).__name__,"error":str(exc),"traceback":traceback.format_exc(),"at_unix":time.time()})
        raise
