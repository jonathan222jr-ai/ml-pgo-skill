import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home()/"mlpgo"))
from agent.drgpum import parse_profile, human_bytes

stages = ["s1_context","s2_model","s3_input","s4_forward","s5_backward","s6_optim"]
labels = {"s1_context":"CUDA context only","s2_model":"+ model.to(device)",
          "s3_input":"+ input tensors","s4_forward":"+ forward pass",
          "s5_backward":"+ backward","s6_optim":"+ optimizer.step()"}

hdr = "{:<22} {:>4} {:>10}   {}".format("stage","objs","peak","new allocations this stage")
print(hdr); print("-"*80)
prev = []
for s in stages:
    d = pathlib.Path("out_" + s) / "gvprof-measurements" / "memory_liveness"
    if not (d/"memory_liveness.txt").is_file():
        print("{:<22} (no profile produced)".format(labels[s])); continue
    p = parse_profile(d)
    sizes = sorted((o.size_bytes or 0) for o in p.objects.values())
    tmp, added = list(prev), []
    for v in sizes:
        if v in tmp: tmp.remove(v)
        else: added.append(v)
    peak = human_bytes(p.current_memory_peak or 0)
    newtxt = ", ".join(human_bytes(a) for a in sorted(added, reverse=True)[:6]) or "(none)"
    print("{:<22} {:>4} {:>10}   {}".format(labels[s], len(p.objects), peak, newtxt))
    prev = sizes
