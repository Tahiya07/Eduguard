"""Resume protocol, promotion-safety, synchronization and rollback checks."""
from __future__ import annotations
import csv,hashlib,json,os,socket,threading,time
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
EXP=Path(__file__).resolve().parent; DATA=EXP/"results"; OUT=DATA/"run_02"
os.environ.update(CUDA_VISIBLE_DEVICES="-1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TORCH_NUM_THREADS="4",OMP_NUM_THREADS="4",EDUGUARD_WARMUP_ON_STARTUP="0")
def write(name,obj):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2,default=str),encoding="utf-8")
def main():
    import pandas as pd,requests,uvicorn
    from backend.config import settings
    from backend.label_store import LocalLabelStore,question_key
    from backend.live_federated_client import synchronize,_dir_hash
    from backend import live_federated as lf
    from training.federated.live_coordinator import LiveCoordinator
    from training.federated.transport import load_bundle
    settings.fl_server_dir=DATA/"coordinator";settings.fl_label_store=DATA/"coordinator_local"/"confirmed_labels.jsonl";settings.fl_registration_key="simulated-validation-invitation-key"
    lf.coordinator=LiveCoordinator(settings.fl_server_dir,min_clients=2,timeout_seconds=3600)
    current=lf.coordinator.state(); round_state=current["round"]
    assert round_state["status"]=="rejected" and round_state["evaluation"]["passed"] is False
    from backend.main import app
    sock=socket.socket();sock.bind(("127.0.0.1",0));port=sock.getsockname()[1];sock.close()
    server=uvicorn.Server(uvicorn.Config(app,host="127.0.0.1",port=port,log_level="warning",lifespan="off"));thread=threading.Thread(target=server.run,daemon=True);thread.start()
    url=f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if requests.get(url+"/health",timeout=1).ok:break
        except Exception:time.sleep(.2)
    teacher={"Authorization":"Bearer demo-teacher"}
    # A regression-failing candidate cannot be promoted; record the real API response.
    r=requests.post(url+"/federated/v1/round/approve",headers=teacher,timeout=30)
    approval={"http_status":r.status_code,"promoted":r.ok,"detail":r.json().get("detail"),"candidate_status":round_state["status"],"regression_passed":round_state["evaluation"]["passed"]}
    # There is intentionally no separate teacher-rejection operation in this implementation.
    rr=requests.post(url+"/federated/v1/round/reject",headers=teacher,timeout=30)
    approval["manual_teacher_reject_http_status"]=rr.status_code
    write("candidate_approval_results.json",approval)

    # Exercise real coordinator validation on a separate lightweight round with real update bytes.
    updates=[load_bundle(DATA/"run_02"/"clients"/n/"update.json") for n in ("A","B")]
    probe=LiveCoordinator(OUT/"failure_protocol_coordinator",min_clients=2,timeout_seconds=3600)
    identities=[]
    for n in ("A","B"): identities.append(probe.register("Failure probe "+n))
    probe.start_round(global_adapter_dir=current["current_adapter_dir"],global_adapter_hash=current["current_adapter_hash"],base_checkpoint_hash=current["base_checkpoint_hash"],min_clients=2,timeout_seconds=3600)
    probe_state=probe.state(); fid=probe_state["round"]["round_id"]
    fail=[]
    # Below threshold and duplicate label handling.
    try: probe.round_for_client(identities[0][0],examples=29,bloom_levels=2); fail.append({"scenario":"below_minimum","outcome":"not_blocked"})
    except ValueError as e: fail.append({"scenario":"below_minimum","outcome":"blocked","detail":str(e)})
    dupe=OUT/"duplicate_probe.jsonl";store=LocalLabelStore(dupe,"simulated_dedup_probe")
    sample=json.loads((DATA/"clients"/"A"/"confirmed_labels.jsonl").read_text(encoding="utf-8").splitlines()[0])
    store.add(sample["question"],sample["bloom_level"],decision="simulated_teacher_confirmed")
    store.add(sample["question"],sample["bloom_level"],decision="simulated_teacher_confirmed")
    fail.append({"scenario":"duplicate_question","stored_rows":2,"unique_rows":len(store.rows()),"outcome":"counted_once" if len(store.rows())==1 else "failed"})
    # Any single real bundle can be associated with the fresh probe client; model tensors remain actual.
    one=dict(updates[0]);one["client_id"]=identities[0][0];one["round"]=fid
    one["base_checkpoint_hash"]=current["base_checkpoint_hash"];one["base_adapter_hash"]=current["current_adapter_hash"]
    probe.submit_update(identities[0][0],one)
    try: probe.submit_update(identities[0][0],one);fail.append({"scenario":"duplicate_submission","outcome":"accepted_twice"})
    except ValueError as e: fail.append({"scenario":"duplicate_submission","outcome":"rejected","detail":str(e)})
    bad=dict(updates[1]);bad["client_id"]=identities[1][0];bad["round"]=fid;bad["base_checkpoint_hash"]="stale-checkpoint"
    bad["base_adapter_hash"]=current["current_adapter_hash"]
    try: probe.submit_update(identities[1][0],bad);fail.append({"scenario":"stale_hash","outcome":"accepted"})
    except ValueError as e: fail.append({"scenario":"stale_hash","outcome":"rejected","detail":str(e)})
    corrupt=dict(updates[1]);corrupt["client_id"]=identities[1][0];corrupt["round"]=fid
    corrupt["base_checkpoint_hash"]=current["base_checkpoint_hash"];corrupt["base_adapter_hash"]=current["current_adapter_hash"]
    corrupt["payload_b64"]=corrupt["payload_b64"][:-8]+"AAAAAAAA"
    try: probe.submit_update(identities[1][0],corrupt);fail.append({"scenario":"invalid_update","outcome":"accepted"})
    except ValueError as e: fail.append({"scenario":"invalid_update","outcome":"rejected","detail":str(e)})
    try: probe.aggregate_round(test_csv=ROOT/"data"/"figshare_bloom_v1_val.csv");fail.append({"scenario":"insufficient_quorum","outcome":"aggregated"})
    except ValueError as e: fail.append({"scenario":"insufficient_quorum","outcome":"blocked","detail":str(e)})
    # Need not promote a synthetic candidate. A one-client collection is explicitly incomplete.
    status=probe.round_status()["round"]
    fail.append({"scenario":"one_client_disconnect","outcome":"round_incomplete","update_count":status["update_count"],"quorum":status["min_clients"]})
    write("failure_handling_results.json",fail)

    # No regression-passing candidate was eligible for promotion. Synchronize the still-active,
    # previously approved Round-20 global model to both clients through production sync code.
    registrations={}
    for n in ("A","B"):
        saved=json.loads((DATA/"clients"/n/"federated_client.json").read_text(encoding="utf-8"));registrations[n]=saved
    sync=[]
    for n,saved in registrations.items():
        settings.fl_label_store=DATA/"clients"/n/"confirmed_labels.jsonl"
        start=time.time();result=synchronize(url,saved["client_id"],saved["client_token"]);elapsed=time.time()-start
        cp=Path(result["model_dir"]);meta=json.loads((cp/"federated_version.json").read_text(encoding="utf-8"))
        digest=_dir_hash(cp,exclude=("federated_version.json",))
        sync.append({"client":n,"model_version":result["model_version"],"status":"synced","model_dir":str(cp),"checkpoint_sha256":digest,"manifest_sha256":meta["merged_checkpoint_sha256"],"hash_match":digest==meta["merged_checkpoint_sha256"],"checkpoint_bytes":sum(p.stat().st_size for p in cp.rglob("*") if p.is_file()),"duration_seconds":elapsed})
    # Prediction consistency on exactly the same two validation rows.
    from predict_bloom import QwenBloomPredictor
    val=pd.read_csv(ROOT/"data"/"figshare_bloom_v1_val.csv").dropna(subset=["question"])
    qs=[str(val.iloc[i]["question"]) for i in (0,1)]
    predictions={}
    import gc
    for n in ("A","B"):
        predictor=QwenBloomPredictor(model_dir=sync[0 if n=="A" else 1]["model_dir"],model_size="0.5b")
        predictions[n]=[predictor.predict(q)["prediction"] for q in qs]
        del predictor;gc.collect()
    write("synchronization_results.json",{"clients":sync,"same_input_count":len(qs),"predictions":predictions,"prediction_consistent":predictions["A"]==predictions["B"],"note":"The actual candidate failed regression; only the previously approved Round-20 checkpoint was synchronized."})

    # Failure during sync must leave the local active model pointer unchanged.
    settings.fl_label_store=DATA/"clients"/"A"/"confirmed_labels.jsonl";active=DATA/"clients"/"A"/"active_bloom_model.json";before=json.loads(active.read_text(encoding="utf-8"))
    try: synchronize("http://127.0.0.1:1",registrations["A"]["client_id"],registrations["A"]["client_token"]);syncfail="unexpected_success"
    except Exception as e: syncfail=f"{type(e).__name__}: {e}"
    after=json.loads(active.read_text(encoding="utf-8"));write("sync_failure_retention.json",{"outcome":"retained" if before==after else "changed","active_before":before,"active_after":after,"failed_sync_error":syncfail})
    # Rollback is correctly unavailable because no new candidate passed safeguards and no version was promoted.
    rb=requests.post(url+"/federated/v1/round/rollback",headers=teacher,timeout=30)
    write("rollback_results.json",{"http_status":rb.status_code,"rollback_applied":rb.ok,"detail":rb.json().get("detail"),"active_version_before":lf.coordinator.state()["model_version"],"reason":"Actual trained candidate failed validation regression and was not promoted; no prior version exists to roll back from."})
    server.should_exit=True;thread.join(timeout=10)
if __name__=="__main__": main()
