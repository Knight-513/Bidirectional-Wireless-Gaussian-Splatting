import torch
import torch.nn as nn
from dataclasses import dataclass
import taichi as ti
import taichi.math as tm
from dataclass_wizard import YAMLWizard
import torch
from pytorch_msssim import ssim
from utils_taichi import Signal2Spectrum

vec136f = ti.types.vector(136, ti.f32)



class LossFunction(nn.Module):
    @dataclass
    class LossFunctionConfig(YAMLWizard):
        lambda_value: float = 0.2
        #enable_regularization: bool = True


    def __init__(self, config: LossFunctionConfig):
        super().__init__()
        self.config = config

    def forward(self, Spectrum_pred, Spectrum_gt,spectrum_factors,Transform, CSI_gt, CSI_pred):

        Spectrum_gt_denorm = Transform.denormalize(Spectrum_gt,spectrum_factors)
        Spectrum_pred_denorm = Transform.denormalize(Spectrum_pred,spectrum_factors)

        Spectrum_gt_denorm = Transform.dBlize(Spectrum_gt_denorm)
        Spectrum_pred_denorm = Transform.dBlize(Spectrum_pred_denorm)

        #1 get the MSE loss
        L1_loss = torch.abs(Spectrum_pred_denorm - Spectrum_gt_denorm).mean()

        MSE_loss = ((Spectrum_pred_denorm - Spectrum_gt_denorm)**2).mean()

        gain_pred = (torch.abs(CSI_pred.conj().T @ CSI_pred)**2).squeeze()

        gain_pred_dB = -10 * torch.log10(gain_pred)

        gain_gt = (torch.abs(CSI_gt.conj().T @ CSI_gt)**2).squeeze()

        gain_gt_dB = -10 * torch.log10(gain_gt)

        #2 get the gain loss

        Loss_gain = torch.abs(gain_pred_dB - gain_gt_dB).mean()

        
        Final_loss = MSE_loss + self.config.lambda_value * Loss_gain

        ##print("\nLoss:",Final_loss, self.config.lambda_value * Loss_gain)
        return Final_loss, Loss_gain

    def _regularization_loss(self, point_invalid_mask, Ellipsoid_features):
        """ add regularization loss to pointcloud_features, especially for s.
        exp(s) is the length of three-major axis of the ellipsoid. we don't want
        it to be too large. first we try L2 regularization.

        Args:
            pointcloud_features (_type_): _description_
        """
        s = Ellipsoid_features[point_invalid_mask, 4:7]
        exp_s = torch.exp(s)
        regularization_loss = torch.norm(exp_s, dim=1).mean()
        return regularization_loss
