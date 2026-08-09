from common import *
m = SimpleNet().to(device); opt = optim.Adam(m.parameters(), lr=1e-3)
x = torch.randn(128, 1024, device=device); y = torch.randint(0,10,(128,), device=device)
loss = nn.CrossEntropyLoss()(m(x), y); opt.zero_grad(); loss.backward(); opt.step()
torch.cuda.synchronize(); print("s6 done")
