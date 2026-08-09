from common import *
m = SimpleNet().to(device)
x = torch.randn(128, 1024, device=device); y = torch.randint(0,10,(128,), device=device)
out = m(x); torch.cuda.synchronize(); print("s4 done")
