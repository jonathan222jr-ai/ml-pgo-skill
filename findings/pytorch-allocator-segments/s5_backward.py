from common import *
m = SimpleNet().to(device)
x = torch.randn(128, 1024, device=device); y = torch.randint(0,10,(128,), device=device)
loss = nn.CrossEntropyLoss()(m(x), y); loss.backward(); torch.cuda.synchronize(); print("s5 done")
