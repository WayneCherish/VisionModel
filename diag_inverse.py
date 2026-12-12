import torch
print("torch", torch.__version__, "cuda", torch.version.cuda)
a = torch.eye(4).cuda()
try:
    r = torch.inverse(a)
    print("CUDA inverse OK", r.shape)
except Exception as e:
    print("CUDA inverse FAIL:", str(e)[:300])
b = torch.eye(4)
print("CPU inverse OK", torch.inverse(b).shape)
# 尝试 float64 / float32
for dt in [torch.float32, torch.float64]:
    try:
        torch.inverse(torch.eye(4, dtype=dt).cuda())
        print("cuda inverse dtype", dt, "OK")
    except Exception as e:
        print("cuda inverse dtype", dt, "FAIL", str(e)[:120])
