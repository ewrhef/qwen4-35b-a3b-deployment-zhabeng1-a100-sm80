// torch.ops.zb1.* 注册（实现见 zb1_ops.cu）
#include <torch/library.h>
#include <ATen/ATen.h>
void moe_smallm(const at::Tensor& x, const at::Tensor& w13, const at::Tensor& w13s, const at::Tensor& w2,
                const at::Tensor& w2s, const at::Tensor& ids, const at::Tensor& tw, const at::Tensor& xq,
                const at::Tensor& xs, const at::Tensor& meta, const at::Tensor& act_exp,
                const at::Tensor& act_cnt, const at::Tensor& pairs, const at::Tensor& h, const at::Tensor& out);
void hc2_mix(const at::Tensor& xn, const at::Tensor& wd, const at::Tensor& wu, const at::Tensor& part,
             const at::Tensor& counter, const at::Tensor& t2, const at::Tensor& out, int64_t hc, int64_t hs);
TORCH_LIBRARY(zb1, m) {
  m.def("moe_smallm", &moe_smallm);
  m.def("hc2_mix", &hc2_mix);
}
