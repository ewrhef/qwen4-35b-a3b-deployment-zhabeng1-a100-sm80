exec(open('/opt/sglang_a100/debug_hc.py').read().split("for name,o")[0])
def run(wu2,ws2,label):
 o=torch.empty(M,HS,device='cuda',dtype=torch.bfloat16); tt=torch.empty(8,256,device='cuda',dtype=torch.float32)
 rc=V6.hc_mix_int8_forward(cp(x),cp(wdq),cp(wds),cp(wu2),cp(ws2),cp(o),cp(tt),M,HC,HS,256,K,ctypes.c_void_p(S)); torch.cuda.synchronize()
 up=tt[:M].float()@(wu2.float()*ws2.view(HC*HS,1)).T
 gate=torch.sigmoid(up).view(M,HC,HS); ref=(gate*x.float().view(M,HC,HS)).mean(1)
 print(label,'rc',rc,'cos',torch.nn.functional.cosine_similarity(o.float().flatten(),ref.flatten(),0).item(),'first',o[0,:4].tolist(),ref[0,:4].tolist())
# 1) int8 random weights, scale all 1
wu1=(torch.randint(-127,128,(HC*HS,256),device='cuda',dtype=torch.int8)).contiguous(); ws1=torch.ones(HC*HS,device='cuda',dtype=torch.float32)
run(wu1,ws1,'int8 random scale1')
# 2) ones weights, random row scale
wu2=torch.ones(HC*HS,256,dtype=torch.int8,device='cuda').contiguous(); ws2=(torch.rand(HC*HS,device='cuda')+0.1).float()
run(wu2,ws2,'ones random scale')
# 3) normal quant but scale all 1
run(wuq,torch.ones(HC*HS,device='cuda',dtype=torch.float32),'normal q scale1')
# 4) normal quant but weights rounded to multiple
