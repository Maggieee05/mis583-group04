"""Six independent Bernoulli labels; all loss calculations use float32."""
import torch
import torch.nn.functional as F


def class_weights(labels, beta=0.5):
    labels = labels.float()
    n = len(labels)
    counts = torch.stack(((1 - labels).sum(0), labels.sum(0)), dim=1)
    if (counts == 0).any():
        raise ValueError('Every label needs positive and negative TRAIN examples.')
    raw = (n / (2 * counts)).pow(beta)
    return raw / ((counts / n) * raw).sum(1, keepdim=True)


def symmetric_bernoulli_kl(z1, z2):
    # 0.5 * [KL(Bern(p)||Bern(q)) + KL(Bern(q)||Bern(p))].
    # Exact stable logit identity; keep gradients through BOTH predictions.
    z1, z2 = z1.float(), z2.float()
    return 0.5 * (z1.sigmoid() - z2.sigmoid()) * (z1 - z2)


def objective(z1, z2, y, weights, method='label', gamma=1., epsilon=0.1,
              no_confidence=False, no_class=False):
    z1, y = z1.float(), y.float()
    bce1 = F.binary_cross_entropy_with_logits(z1, y, reduction='none')
    state_weights = weights.T.gather(0, y.long())
    if method == 'baseline':
        return bce1.mean(), z1.new_zeros(())
    if method == 'class_bce':
        return (bce1 * state_weights).mean(), z1.new_zeros(())
    if z2 is None:
        raise ValueError('This method requires two independent dropout passes.')
    z2 = z2.float()
    supervised = 0.5 * (bce1.mean() + F.binary_cross_entropy_with_logits(z2, y))
    distance = symmetric_bernoulli_kl(z1, z2)
    if method == 'two_pass':
        return supervised, z1.new_zeros(())
    if method == 'rdrop':
        return supervised, distance.mean()
    mean_prob = 0.5 * (z1.sigmoid() + z2.sigmoid())
    confidence = y * mean_prob + (1 - y) * (1 - mean_prob)
    g = (epsilon + (1 - epsilon) * confidence.pow(gamma)).detach()
    if no_confidence:
        g = torch.ones_like(g)
    if no_class:
        state_weights = torch.ones_like(state_weights)
    w = state_weights * g
    if method == 'sample':
        return supervised, (w.mean(1) * distance.mean(1)).mean()
    if method != 'label':
        raise ValueError(method)
    # Fixed denominator B*K, NOT sum(w).
    return supervised, (w * distance).mean()


def consistency_coefficient(step, total_steps, maximum):
    progress = step / max(total_steps, 1)
    return maximum * max(0., min(1., (progress - 0.1) / 0.1))
