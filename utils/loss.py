import kornia.filters
import torch
import torch.nn.functional as F
from torch import nn


class JointGrad(nn.Module):
    def forward(self, im_fus, im_ir, im_vi):
        ir_lap = kornia.filters.laplacian(im_ir, 3)
        vi_lap = kornia.filters.laplacian(im_vi, 3)
        fused_lap = kornia.filters.laplacian(im_fus, 3)
        target = torch.where(ir_lap.abs() >= vi_lap.abs(), ir_lap, vi_lap)
        return F.l1_loss(target, fused_lap)


class WarmFusionLoss(nn.Module):
    """Warm-up loss with the defaults from Eq. (16) and Appendix K."""

    def __init__(self, *, intensity_weight=1.0, sobel_weight=2.0, joint_grad_weight=0.0):
        super().__init__()
        self.intensity_weight = intensity_weight
        self.sobel_weight = sobel_weight
        self.joint_grad_weight = joint_grad_weight
        self.joint_grad = JointGrad()
        gx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
        self.register_buffer("sobel", torch.stack((gx, gx.T)).unsqueeze(1))

    def forward(self, a, b, fused):
        grad_a, grad_b, grad_f = (
            F.conv2d(image, self.sobel, padding=1).abs().sum(dim=1, keepdim=True)
            for image in (a, b, fused)
        )
        intensity = F.l1_loss(fused, torch.maximum(a, b))
        gradient = F.l1_loss(grad_f, torch.maximum(grad_a, grad_b))
        loss = self.intensity_weight * intensity + self.sobel_weight * gradient
        if self.joint_grad_weight:
            loss = loss + self.joint_grad_weight * self.joint_grad(fused, a, b)
        return loss


def relation_targets(relation, shared_encoder):
    c_a, u_a = shared_encoder.decompose(relation.z_a)
    c_b, u_b = shared_encoder.decompose(relation.z_b)
    d = relation.d.unsqueeze(-1)
    return c_a, c_b, d * u_a + (1.0 - d) * u_b


def relation_fusion_loss(relation, z_f, shared_encoder):
    """Relation-constrained supervision, Eqs. (5)-(10)."""
    c_a, c_b, target_offset = relation_targets(relation, shared_encoder)
    c_f, u_f = shared_encoder.decompose(z_f)
    shared = (2.0 - F.cosine_similarity(c_f, c_a, dim=-1)
              - F.cosine_similarity(c_f, c_b, dim=-1)).mean()
    complementary = ((1.0 - relation.m) * (
        1.0 - F.cosine_similarity(u_f, target_offset, dim=-1)
    )).mean()
    coordination = F.relu(u_f.norm(dim=-1) - relation.r).mean()
    return shared + complementary + coordination, {
        "Lshr": shared, "Lcmp": complementary, "Lcrd": coordination,
    }


def relation_weight(relation):
    return (relation.m + 0.5 * (2.0 * relation.d - 1.0).abs() - 0.5 * relation.r).sigmoid()


def weighted_score(values, weights):
    return (weights * values).sum(dim=-1) / (weights.sum(dim=-1) + 1e-6)


def source_ranking_loss(relations, weights):
    """Source-source ranking, Eqs. (11)-(12)."""
    scores = [
        weighted_score(F.cosine_similarity(pair.z_a, pair.z_b, dim=-1), w)
        for pair, w in zip(relations, weights)
    ]
    return ranking_margin(*scores)


def ranking_margin(positive, negative_b, negative_a):
    return 0.5 * (
        F.relu(0.2 - positive + negative_b) + F.relu(0.2 - positive + negative_a)
    ).mean()


def fused_ranking_loss(relations, weights, z_f, shared_encoder):
    """Source-fused ranking, Eqs. (13)-(14), using one F for all three pairs."""
    c_f, u_f = shared_encoder.decompose(z_f)
    scores = []
    for pair, w in zip(relations, weights):
        c_a, c_b, target_offset = relation_targets(pair, shared_encoder)
        shared = F.cosine_similarity(c_f, c_a, dim=-1) + F.cosine_similarity(c_f, c_b, dim=-1)
        complementary = F.cosine_similarity(u_f, target_offset, dim=-1)
        scores.append(weighted_score(pair.m * shared + (1.0 - pair.m) * complementary, w))
    return ranking_margin(*scores)
