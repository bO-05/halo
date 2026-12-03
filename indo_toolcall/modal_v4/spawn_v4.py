import modal, sys, json, time
name, path = sys.argv[1], sys.argv[2]
fc = modal.Function.from_name("halo-eval-v4", "eval_model").spawn(name, path, 3600, [0, 1, 2])
print(fc.object_id); open(f"spawn_{name}.json", "w").write(json.dumps({"call": fc.object_id, "path": path, "t": time.time()}))
