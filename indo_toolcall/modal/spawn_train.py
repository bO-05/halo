"""Spawn training on the DEPLOYED app (modal deploy modal/app_train.py first). The call keeps running if this shell dies.
Poll:  python -c "import modal; print(modal.FunctionCall.from_id('<id>').get(timeout=60))"   or look for checkpoint-784 on the volume."""
import modal, json, time
fc = modal.Function.from_name("halo-sft-id-toolcall-v3", "train_full").spawn()
print(fc.object_id); open("v3train_call.json", "w").write(json.dumps({"call_id": fc.object_id, "t": time.time()}))
