"""Small mathematical checks; no downloads or dataset required."""
import torch
import torch.nn.functional as F
from losses import class_weights, symmetric_bernoulli_kl, objective, consistency_coefficient

torch.manual_seed(17)
y = torch.randint(0, 2, (20, 6)).float()
y[0] = 0
y[1] = 1
w = class_weights(y)
freq = torch.stack(((1-y).mean(0), y.mean(0)), dim=1)
torch.testing.assert_close((freq * w).sum(1), torch.ones(6))
z1 = torch.randn(20, 6, requires_grad=True)
z2 = torch.randn(20, 6, requires_grad=True)
p, q = z1.sigmoid(), z2.sigmoid()
explicit = .5 * (p * (p/q).log() + (1-p) * ((1-p)/(1-q)).log()
                  + q * (q/p).log() + (1-q) * ((1-q)/(1-p)).log())
torch.testing.assert_close(symmetric_bernoulli_kl(z1, z2), explicit, atol=1e-6, rtol=1e-5)
torch.testing.assert_close(symmetric_bernoulli_kl(z1, z1), torch.zeros_like(z1))
torch.testing.assert_close(symmetric_bernoulli_kl(z1, z2), symmetric_bernoulli_kl(z2, z1))
for method in ['baseline', 'class_bce', 'two_pass', 'rdrop', 'sample', 'label']:
    sup, con = objective(z1, z2, y, w, method)
    assert torch.isfinite(sup + con)
    if method in ['baseline', 'class_bce', 'two_pass']:
        assert con.item() == 0
    (sup + con).backward(retain_graph=True)
    assert torch.isfinite(z1.grad).all()
    z1.grad = None
    z2.grad = None
sup, con = objective(z1, z2, y, w, 'label', no_class=True, no_confidence=True)
_, rdrop = objective(z1, z2, y, w, 'rdrop')
torch.testing.assert_close(con, rdrop)
# Verify detached confidence gradients and fixed B*K normalization explicitly.
q_true = (y * (p+q)/2 + (1-y) * (1-(p+q)/2)).detach()
state = w.T.gather(0, y.long())
reference = (state * (.1 + .9*q_true) * symmetric_bernoulli_kl(z1, z2)).mean()
_, actual = objective(z1, z2, y, w, 'label')
torch.testing.assert_close(actual, reference)
for a, b in zip(torch.autograd.grad(actual, (z1,z2), retain_graph=True),
                torch.autograd.grad(reference, (z1,z2), retain_graph=True)):
    torch.testing.assert_close(a,b)
# Extreme logits must not overflow the Bernoulli KL calculation.
extreme = symmetric_bernoulli_kl(torch.tensor([[1000.,-1000.]]), torch.tensor([[-1000.,1000.]]))
assert torch.isfinite(extreme).all() and (extreme >= 0).all()
assert consistency_coefficient(0, 100, 1) == 0
assert consistency_coefficient(10, 100, 1) == 0
assert abs(consistency_coefficient(15, 100, 1)-.5) < 1e-8
assert consistency_coefficient(20, 100, 1) == 1
# Actual-example weighting matches a full batch, including uneven microbatches.
linear = torch.nn.Linear(3, 6)
x = torch.randn(7,3)
target = y[:7]
full = F.binary_cross_entropy_with_logits(linear(x), target)
full.backward()
expected = linear.weight.grad.clone()
linear.zero_grad()
for begin, end in [(0,3),(3,6),(6,7)]:
    (F.binary_cross_entropy_with_logits(linear(x[begin:end]), target[begin:end]) * (end-begin)/7).backward()
torch.testing.assert_close(linear.weight.grad, expected)
print('PASS: KL formula, finite gradients, detached confidence, class normalization, methods, warmup and uneven accumulation.')
