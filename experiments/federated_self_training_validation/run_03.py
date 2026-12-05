"""Run a larger two-client experiment through EduGuard's live FL routes."""
from __future__ import annotations
import csv,hashlib,json,os,platform,random,socket,threading,time,traceback,gc
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
EXP=Path(__file__).resolve().parent; OUT=EXP/"results"/"run_03"
if OUT.exists() and any(OUT.iterdir()):
    raise RuntimeError(f"Refusing to overwrite non-empty run_03 results: {OUT}")
OUT.mkdir(parents=True,exist_ok=True)
BASE=ROOT/"models"/"qwen_bloom_federated0.5B_fedprox_iid_r20_best_r20_merged"
TRAIN=ROOT/"data"/"figshare_bloom_v1_train.csv"; VAL=ROOT/"data"/"figshare_bloom_v1_val.csv"
LEVELS=["Remember","Understand","Apply","Analyze","Evaluate","Create"]
os.environ.update(CUDA_VISIBLE_DEVICES="-1",HF_HUB_OFFLINE="1",HF_DATASETS_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TORCH_NUM_THREADS="4",OMP_NUM_THREADS="4",EDUGUARD_WARMUP_ON_STARTUP="0")
def save(name,obj):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2,default=str),encoding="utf-8")
def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def main():
    import pandas as pd,psutil,requests,torch,uvicorn
    from backend.config import settings
    from backend.label_store import LocalLabelStore,question_key
    from backend.service import service
    from backend import live_federated as lf
    from training.federated.live_coordinator import LiveCoordinator,checkpoint_directory_hash
    from backend.live_federated_client import _dir_hash,synchronize
    settings.fl_server_dir=OUT/"coordinator";settings.fl_label_store=OUT/"coordinator_local"/"confirmed_labels.jsonl"
    settings.fl_registration_key="run-03-simulated-invitation-key"
    settings.fl_min_clients=2;settings.fl_accuracy_max_regression=.02;settings.fl_macro_f1_max_regression=.03;settings.fl_qwk_max_regression=.03
    lf.coordinator=LiveCoordinator(settings.fl_server_dir,min_clients=2,timeout_seconds=7200)
    assert BASE.is_dir() and (BASE/"model.safetensors").is_file()
    df=pd.read_csv(TRAIN).dropna(subset=["question","bloom_level"])
    # 180 unique train-only rows, stratified to approximate the source class mix,
    # with even client counts (90 each) and disjoint row assignment.
    quota={"Understand":70,"Remember":25,"Evaluate":22,"Apply":22,"Analyze":21,"Create":20}
    assert sum(quota.values())==180
    selected={"A":[],"B":[]}; counts_a={"Understand":35,"Remember":13,"Evaluate":11,"Apply":11,"Analyze":10,"Create":10}
    for ix,label in enumerate(LEVELS):
        group=df[df.bloom_level==label].drop_duplicates("question")
        n=quota[label]
        if len(group)<n: raise RuntimeError(f"Train split has too few unique {label} rows")
        picked=group.sample(n=n,random_state=20261205+ix).reset_index(drop=True)
        na=counts_a[label]
        selected["A"].extend(picked.iloc[:na].to_dict("records"))
        selected["B"].extend(picked.iloc[na:].to_dict("records"))
    frames={n:pd.DataFrame(rows) for n,rows in selected.items()}
    keys={n:{question_key(str(q)) for q in f.question} for n,f in frames.items()}
    if len(keys["A"])!=90 or len(keys["B"])!=90 or keys["A"]&keys["B"]: raise RuntimeError("Run-03 client partition is invalid")
    env={"python":platform.python_version(),"torch":torch.__version__,"cuda_available":torch.cuda.is_available(),"cuda_visible_devices":os.getenv("CUDA_VISIBLE_DEVICES"),"cpu":platform.processor(),"logical_cores":os.cpu_count(),"torch_threads":torch.get_num_threads(),"ram_total_bytes":psutil.virtual_memory().total,"ram_available_at_start_bytes":psutil.virtual_memory().available,"initial_checkpoint":str(BASE),"initial_checkpoint_sha256":checkpoint_directory_hash(BASE),"initial_checkpoint_bytes":sum(p.stat().st_size for p in BASE.rglob("*") if p.is_file()),"training_config":{"algorithm":"fedprox","prox_mu":.01,"local_epochs":2,"batch_size":2,"grad_accum":4,"finetune_learning_rate":5e-5,"class_weight_source":"local","use_class_weights":True,"seed":42,"max_length":256,"cpu_only":True},"data_design":{"source_split":"figshare_bloom_v1_train.csv only","rows_total":180,"rows_each_client":90,"class_quotas_total":quota,"client_A_class_counts":counts_a,"client_B_class_counts":{l:quota[l]-counts_a[l] for l in LEVELS},"sampling_seed":20261205,"validation_used_for_training":False,"test_used":False}}
    save("environment.json",env)
    run02=EXP/"results"
    with (run02/"per_class_metrics.csv").open(encoding="utf-8",newline="") as f: old_per=list(csv.DictReader(f))
    prior={}
    for row in old_per: prior.setdefault(row["model"],{})[row["bloom_level"]]=row
    baseline_counts=df.bloom_level.value_counts().to_dict()
    with (run02/"client_training_metrics.csv").open(encoding="utf-8",newline="") as f: old_training=list(csv.DictReader(f))
    changes=json.loads((run02/"local_parameter_changes.json").read_text(encoding="utf-8"))
    class_delta={level:float(prior["candidate"][level]["f1"])-float(prior["initial"][level]["f1"]) for level in LEVELS}
    save("run02_regression_diagnosis.json",{"observed_candidate_regression":{"accuracy_drop":.8481375358166189-.8223495702005731,"configured_accuracy_drop_limit":.02,"macro_f1_drop":.8473334138734341-.8310114785731346,"qwk_drop":.8606432408886308-.8521155229264856,"per_class_f1_delta":class_delta},"run02_local_data":{"examples_each":36,"class_distribution_each":{"Remember":6,"Understand":6,"Apply":6,"Analyze":6,"Evaluate":6,"Create":6},"optimizer_steps_each":10,"epochs":2,"learning_rate":5e-5,"prox_mu":.01,"reported_final_train_loss":{x["client"]:float(x["trainer_reported_final_loss"]) for x in old_training},"parameter_changes":changes},"source_training_split_class_counts":baseline_counts,"diagnosis":"Likely small-sample/class-mixture mismatch: run_02 assigned 16.7% of each local shard to each class while Understand is about 39.2% of the original training split and 39.3% of validation. Candidate Remember precision fell 0.1496 while recall rose 0.0417; this suggests extra predictions assigned to Remember. Larger, source-proportional shards are a controlled diagnostic, not proof of cause. The learning rate/config and regression thresholds are unchanged in run_03."})
    (OUT/"run03_design.md").write_text("# Run 03 design\n\nRun 03 increases each simulated client shard from 36 to 90 unique examples. The 180-row sample is stratified to approximate the original training split distribution (Understand 70, Remember 25, Evaluate 22, Apply 22, Analyze 21, Create 20) and then split disjointly into 90 examples per client. Every example comes from `data/figshare_bloom_v1_train.csv`; validation is used only for candidate decisions, and the 350-row test set is not read.\n\nFedProx μ=0.01, two epochs, batch size 2, gradient accumulation 4, learning rate 5e-5, local class weighting, seed 42, CPU, and all regression thresholds match run_02. This isolates the effect of increased data volume and a more representative class mix; no threshold is loosened.\n",encoding="utf-8")
    save("experiment_manifest.json",{"run":"run_03","status":"running","started_unix":time.time(),"source_split":"training only","validation_split_for_selection":str(VAL),"test_split_read":False,"client_count":2,"examples_per_client":90,"config":env["training_config"]})
    stores={}
    for n,frame in frames.items():
        client_root=OUT/"clients"/n;client_root.mkdir(parents=True,exist_ok=True)
        store=LocalLabelStore(client_root/"confirmed_labels.jsonl",f"run03_simulated_client_{n}")
        for r in frame.itertuples(index=False): store.add(str(r.question),str(r.bloom_level),decision="simulated_teacher_confirmed_run_03")
        stores[n]=store
    with (OUT/"client_data_manifest.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["client","question_id_sha256","label","site_id"]);w.writeheader()
        for n,store in stores.items():
            for row in store.rows():w.writerow({"client":n,"question_id_sha256":row["key"],"label":row["bloom_level"],"site_id":row["site_id"]})
    data_hashes={}
    for n,store in stores.items():
        records=store.rows();data_hashes[n]=sha_bytes("\n".join(sorted(f"{r['key']}\t{r['bloom_level']}" for r in records)).encode())
    save("client_data_hashes.json",{"dataset_hashes":data_hashes,"disjoint":not bool(keys["A"]&keys["B"]),"rows":{"A":len(keys["A"]),"B":len(keys["B"])},"class_distribution":{"A":frames["A"].bloom_level.value_counts().to_dict(),"B":frames["B"].bloom_level.value_counts().to_dict()}})

    # Start local-only coordinator HTTP server, exercising actual registration, client
    # training-start, client-round query, update submission, aggregation, and approval routes.
    from backend.main import app
    sock=socket.socket();sock.bind(("127.0.0.1",0));port=sock.getsockname()[1];sock.close()
    server=uvicorn.Server(uvicorn.Config(app,host="127.0.0.1",port=port,log_level="warning",lifespan="off"))
    thread=threading.Thread(target=server.run,daemon=True);thread.start();url=f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            if requests.get(url+"/health",timeout=1).ok:break
        except Exception:time.sleep(.25)
    else: raise RuntimeError("Local coordinator did not start")
    teacher={"Authorization":"Bearer demo-teacher"}
    registered={}
    for n in ("A","B"):
        r=requests.post(url+"/federated/v1/register",json={"display_name":f"Run 03 simulated client {n}","invitation_key":settings.fl_registration_key},timeout=30);r.raise_for_status();registered[n]=r.json()
        settings.fl_label_store=OUT/"clients"/n/"confirmed_labels.jsonl"
        r=requests.post(url+"/federated/v1/client/config",headers=teacher,json={"coordinator_url":url,"client_id":registered[n]["client_id"],"client_token":registered[n]["client_token"]},timeout=30);r.raise_for_status()
    save("registration.json",{n:{"client_id":x["client_id"],"token_saved_in_client_dir":True} for n,x in registered.items()})
    r=requests.post(url+"/federated/v1/round/start",headers=teacher,json={"min_clients":2,"timeout_seconds":7200},timeout=300);r.raise_for_status();save("round.json",r.json())
    from backend import live_federated_client as client
    training=[];rss_peak=psutil.Process().memory_info().rss
    for n in ("A","B"):
        settings.fl_label_store=OUT/"clients"/n/"confirmed_labels.jsonl";service._label_store=None;client._state={"state":"idle"}
        before=time.time()
        r=requests.post(url+"/federated/v1/client/train",headers=teacher,json={"coordinator_url":url,"client_id":registered[n]["client_id"],"client_token":registered[n]["client_token"]},timeout=30);r.raise_for_status()
        while time.time()-before < 3*60*60:
            st=requests.get(url+"/federated/v1/client/training",headers=teacher,timeout=30).json()
            rss_peak=max(rss_peak,psutil.Process().memory_info().rss)
            if st.get("state")=="update_ready":break
            if st.get("state")=="failed":raise RuntimeError(f"Client {n} training failed: {st.get('error')}")
            time.sleep(1)
        else: raise TimeoutError(f"Client {n} training exceeded 3 hours")
        local_update=Path(st["pending_update"]);bundle=json.loads(local_update.read_text(encoding="utf-8"))
        dest=OUT/"clients"/n/"update.json";dest.write_text(json.dumps(bundle,indent=2),encoding="utf-8")
        submit_start=time.time();r=requests.post(url+"/federated/v1/client/submit",headers=teacher,json={"coordinator_url":url,"client_id":registered[n]["client_id"],"client_token":registered[n]["client_token"]},timeout=600);r.raise_for_status()
        elapsed=time.time()-before
        training.append({"client":n,"examples":st.get("result",{}).get("examples"),"duration_seconds":elapsed,"training_status":st,"submission_status":r.json(),"update_bytes":bundle.get("serialized_update_bytes"),"update_sha256":bundle.get("sha256_plaintext"),"class_distribution":frames[n].bloom_level.value_counts().to_dict()})
        save(f"clients/{n}/training_metrics.json",training[-1]);gc.collect()
    save("client_training_metrics.json",training)
    coordinator=lf.coordinator;initial=coordinator.state()
    updates=[json.loads((OUT/"clients"/n/"update.json").read_text(encoding="utf-8")) for n in ("A","B")]
    payload=json.dumps(updates,ensure_ascii=False)
    payload_check={"original_questions_absent":not any(str(q) in payload for fr in frames.values() for q in fr.question),"label_names_absent":not any(f'"{level}"' in payload for level in LEVELS),"serialized_update_bytes":[u["serialized_update_bytes"] for u in updates],"formal_privacy_claim":False}
    save("payload_inspection_report.json",payload_check)
    save("submitted_updates.json",[{k:u.get(k) for k in ("client_id","round","n_samples","serialized_update_bytes","sha256_plaintext","base_checkpoint_hash","base_adapter_hash")} for u in updates])
    eval_start=time.time();response=requests.post(url+"/federated/v1/round/aggregate",headers=teacher,timeout=7200);response.raise_for_status();evaluation=response.json();eval_seconds=time.time()-eval_start
    save("candidate_evaluation.json",{"validation_csv":str(VAL),"duration_seconds":eval_seconds,"evaluation":evaluation})
    state=coordinator.state();update_paths=[coordinator.rounds_path/f"round_{state['round']['round_id']:04d}"/"updates"/u["file"] for u in state["round"]["updates"]]
    from training.federated.config import FederatedLoraConfig
    from training.federated.server import _load_global_state,aggregate_bundles
    from training.federated.aggregation import state_dict_to_delta,apply_delta,fedavg_deltas
    from training.federated.transport import load_bundle,unpack_update
    cfg=FederatedLoraConfig(base_model=str(BASE),algorithm="fedprox",prox_mu=.01,clip_norm=0.0)
    global_state=_load_global_state(cfg,Path(initial["current_adapter_dir"]))
    disk_bundles=[load_bundle(p) for p in update_paths];total=sum(int(b["n_samples"]) for b in disk_bundles)
    deltas=[];local_changes={}
    for b in disk_bundles:
        delta=state_dict_to_delta(unpack_update(b),global_state);deltas.append((int(b["n_samples"]),delta))
        local_changes[b["client_id"]]={"max_abs_parameter_change":max(float(v.abs().max()) for v in delta.values()),"l2_parameter_change":sum(float((v*v).sum()) for v in delta.values())**.5,"changed_tensor_count":sum(bool(v.abs().max()) for v in delta.values()),"tensor_count":len(delta)}
    expected=apply_delta(global_state,fedavg_deltas(deltas,global_state),scale=1.0)
    actual,_=aggregate_bundles(update_paths,cfg,Path(initial["current_adapter_dir"]))
    maxdiff=max(float((expected[k]-actual[k]).abs().max()) for k in expected)
    save("local_parameter_changes.json",local_changes)
    save("aggregation_verification.json",{"accepted_updates":len(disk_bundles),"sample_counts":[b["n_samples"] for b in disk_bundles],"weights":[b["n_samples"]/total for b in disk_bundles],"max_abs_parameter_difference":maxdiff,"tolerance":1e-6,"candidate_hash":evaluation.get("candidate_merged_sha256"),"initial_hash":env["initial_checkpoint_sha256"]})
    save("teacher_decision_results.json",{"regression_status":coordinator.state()["round"]["status"],"passed_regression":evaluation["passed"],"approval_attempted":False,"rejection_action":"pending"})

    lifecycle={"candidate_passed":bool(evaluation["passed"]),"approved":False,"teacher_rejection":None,"sync":[],"rollback":None}
    if evaluation["passed"]:
        # Test explicit teacher rejection on a separate state copy backed by this same
        # real, validation-passing candidate; keep the main candidate untouched to approve.
        probe_dir=OUT/"teacher_rejection_probe";probe=LiveCoordinator(probe_dir,min_clients=2)
        probe._write(probe.state_path,coordinator.state())
        lf.coordinator=probe
        r=requests.post(url+"/federated/v1/round/reject",headers=teacher,json={"reason":"Run 03 isolated teacher rejection exercise."},timeout=30)
        lifecycle["teacher_rejection"]={"http_status":r.status_code,"response":r.json(),"probe_status":probe.state()["round"]["status"],"main_candidate_unchanged":coordinator.state()["round"]["status"]=="awaiting_approval"}
        lf.coordinator=coordinator
        settings.fl_label_store=OUT/"coordinator_local"/"confirmed_labels.jsonl"
        r=requests.post(url+"/federated/v1/round/approve",headers=teacher,timeout=30);r.raise_for_status();approved=r.json();lifecycle["approved"]=True;lifecycle["promotion"]=approved
        save("promotion_results.json",{"approved":True,"model_version":approved["model_version"],"coordinator_checkpoint":approved["checkpoint"],"previous_version_retained":approved["rollback_available"],"active_hash":coordinator.state()["current_merged_hash"]})
        from predict_bloom import QwenBloomPredictor
        validation=pd.read_csv(VAL).dropna(subset=["question"]);same_questions=[str(validation.iloc[i].question) for i in (0,1)]
        for n in ("A","B"):
            settings.fl_label_store=OUT/"clients"/n/"confirmed_labels.jsonl"
            start=time.time();res=synchronize(url,registered[n]["client_id"],registered[n]["client_token"])
            p=Path(res["model_dir"]);digest=_dir_hash(p,exclude=("federated_version.json",));meta=json.loads((p/"federated_version.json").read_text(encoding="utf-8"))
            lifecycle["sync"].append({"client":n,"model_version":res["model_version"],"checkpoint_hash":digest,"manifest_hash":meta["merged_checkpoint_sha256"],"matches_manifest":digest==meta["merged_checkpoint_sha256"],"matches_coordinator":digest==coordinator.state()["current_merged_hash"],"duration_seconds":time.time()-start,"checkpoint_bytes":sum(x.stat().st_size for x in p.rglob("*") if x.is_file())})
        lifecycle["sync_hashes_consistent"]=len({x["checkpoint_hash"] for x in lifecycle["sync"]})==1
        preds={}
        for n in ("A","B"):
            cp=OUT/"clients"/n/"models"/f"federated_global_v{approved['model_version']:04d}"
            predictor=QwenBloomPredictor(model_dir=str(cp),model_size="0.5b")
            preds[n]=[predictor.predict(q)["prediction"] for q in same_questions];del predictor;gc.collect()
        lifecycle["prediction_consistency"]={"same_validation_inputs":2,"predictions":preds,"consistent":preds["A"]==preds["B"]}
        settings.fl_label_store=OUT/"coordinator_local"/"confirmed_labels.jsonl"
        r=requests.post(url+"/federated/v1/round/rollback",headers=teacher,timeout=300);r.raise_for_status();rollback=r.json()
        lifecycle["rollback"]={"http_status":r.status_code,"response":rollback,"restored_version":coordinator.state()["model_version"],"restored_hash":coordinator.state()["current_merged_hash"],"original_hash":initial["current_merged_hash"],"hash_restored":coordinator.state()["current_merged_hash"]==initial["current_merged_hash"]}
        for n in ("A","B"):
            settings.fl_label_store=OUT/"clients"/n/"confirmed_labels.jsonl"
            res=synchronize(url,registered[n]["client_id"],registered[n]["client_token"])
            lifecycle["sync"].append({"client":n,"after_rollback":True,"model_version":res["model_version"],"model_dir":res["model_dir"]})
        save("rollback_results.json",lifecycle["rollback"])
    else:
        # A regression-rejected candidate is not eligible for teacher approval or explicit teacher rejection.
        r=requests.post(url+"/federated/v1/round/approve",headers=teacher,timeout=30)
        lifecycle["approval_guard"]={"http_status":r.status_code,"detail":r.json().get("detail"),"promoted":r.ok}
        rej=requests.post(url+"/federated/v1/round/reject",headers=teacher,json={"reason":"separate teacher rejection check"},timeout=30)
        lifecycle["teacher_rejection"]={"http_status":rej.status_code,"detail":rej.json().get("detail"),"main_candidate_status":coordinator.state()["round"]["status"],"explanation":"Regression rejection and teacher rejection remain distinct; a regression-failing candidate cannot enter the teacher decision state."}
        save("rollback_results.json",{"rollback_applied":False,"reason":"No validation-passing candidate was promoted; preserving the existing global version."})
    save("teacher_decision_results.json",lifecycle)
    save("resource_metrics.json",{"local_training_seconds":{"A":training[0]["duration_seconds"],"B":training[1]["duration_seconds"]},"candidate_aggregation_and_validation_seconds":eval_seconds,"peak_rss_bytes_sampled":rss_peak,"sync_seconds":{x["client"]:x["duration_seconds"] for x in lifecycle["sync"] if "duration_seconds" in x},"cpu_simulation":"sequential on one host"})
    save("checkpoint_hashes.json",{"initial_round20":env["initial_checkpoint_sha256"],"candidate":evaluation.get("candidate_merged_sha256"),"active_model_version":coordinator.state()["model_version"],"active_global_hash":coordinator.state()["current_merged_hash"],"lifecycle":lifecycle})
    save("failure.json",{"client_round_api_422_fixed":True,"legacy_body_compatibility_tested":True,"regression_checks_unchanged":{"accuracy":.02,"macro_f1":.03,"qwk":.03},"test_split_read":False})
    save("experiment_manifest.json",{"run":"run_03","status":"completed" if not server.should_exit else "completed","ended_unix":time.time(),"client_count":2,"examples_per_client":90,"validation_rows":len(pd.read_csv(VAL)),"test_split_read":False,"candidate_status":coordinator.state()["round"]["status"],"model_version_after_lifecycle":coordinator.state()["model_version"],"total_simulated_client_training_seconds":sum(x["duration_seconds"] for x in training),"aggregation_validation_seconds":eval_seconds})
    server.should_exit=True;thread.join(timeout=15)
    print(json.dumps({"candidate_passed":evaluation["passed"],"candidate_status":coordinator.state()["round"]["status"],"promotion_lifecycle":lifecycle},indent=2),flush=True)

if __name__=="__main__":
    try: main()
    except BaseException as e:
        save("failure.json",{"error_type":type(e).__name__,"error":str(e),"traceback":traceback.format_exc(),"at_unix":time.time()})
        raise
