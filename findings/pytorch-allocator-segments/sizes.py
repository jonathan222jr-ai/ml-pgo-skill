import sys, pathlib
sys.path.insert(0, str(pathlib.Path.home()/"mlpgo"))
from agent.drgpum import parse_profile

d = pathlib.Path("out_s6_optim/gvprof-measurements/memory_liveness")
p = parse_profile(d)
print("every object DrGPUM saw in a full training iteration:")
print("{:>12} {:>10}  {:<28} {}".format("bytes","MiB","ops","interpretation"))
print("-"*84)
KNOWN = {2097152:"kSmallBuffer (2 MiB small-pool segment)",
         20971520:"kLargeBuffer (20 MiB large-pool segment)"}
for o in sorted(p.objects.values(), key=lambda o:-(o.size_bytes or 0)):
    b = o.size_bytes or 0
    ops = ",".join(x.op for x in o.ops) or "ALLOC only"
    note = KNOWN.get(b, "rounded large-pool segment" if b % 2097152 == 0 else "sub-2MiB")
    print("{:>12} {:>10.2f}  {:<28} {}".format(b, b/1048576, ops[:28], note))
print()
tot = sum(o.size_bytes or 0 for o in p.objects.values())
mult = sum(1 for o in p.objects.values() if (o.size_bytes or 0) % 2097152 == 0)
print("objects that are an exact multiple of 2 MiB: {}/{}".format(mult, len(p.objects)))
print("model parameters actually needed: {:.2f} MiB".format((1024*512+512+512*256+256+256*10+10)*4/1048576))
