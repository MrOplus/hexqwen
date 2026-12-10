import sys, numpy as np
a=np.fromfile(sys.argv[1],dtype=np.float32); b=np.fromfile(sys.argv[2],dtype=np.float32)
d=np.abs(a-b); print("max abs diff %.4g, max |logit| %.4g, rel %.3g" % (d.max(), np.abs(a).max(), d.max()/np.abs(a).max()))
ta=np.argsort(-a)[:5]; tb=np.argsort(-b)[:5]
print("top5 a", list(ta), [round(float(a[i]),3) for i in ta]); print("top5 b", list(tb), [round(float(b[i]),3) for i in tb])
pa=np.exp(a-a.max()); pa/=pa.sum(); pb=np.exp(b-b.max()); pb/=pb.sum()
print("KL(a||b) %.3g" % float((pa*(np.log(pa+1e-30)-np.log(pb+1e-30))).sum()))