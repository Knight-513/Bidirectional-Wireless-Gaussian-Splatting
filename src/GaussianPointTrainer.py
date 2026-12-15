# %%
from .GaussianScene import GaussianPointCloudScene
from .CSIDataset import CSIDataset, cycle
from .Forward_backward import GaussianPointCloudRasterisation
from .GaussianPointAdaptiveController import GaussianPointAdaptiveController
import shutil
import taichi as ti
import torch
import argparse
from dataclass_wizard import YAMLWizard
from dataclasses import dataclass
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid
import torchvision.transforms as transforms
from tqdm import tqdm
#import taichi as ti
import os
import matplotlib.pyplot as plt
from matplotlib import cm
from collections import deque
import numpy as np
from typing import Optional
from CSIDataset import*
from Loss import LossFunction
from utils_taichi import Signal2Spectrum
from pytorch_msssim import ssim
import time
import gc
import lpips

ti.init(arch=ti.gpu)



c=299792458.0
pi=3.141592653589793

def plot_spectrum(Spectrum_pred, Spectrum_gt, iteration):
    Spectrum_pred_np = Spectrum_pred.view(180, 180).cpu().detach().numpy()
    Spectrum_gt_np = Spectrum_gt.view(180, 180).cpu().detach().numpy()

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.title(f'Spectrum_pred - Iteration {iteration}')
    plt.imshow(Spectrum_pred_np, cmap='viridis')
    plt.colorbar()

    plt.subplot(1, 2, 2)
    plt.title(f'Spectrum_gt - Iteration {iteration}')
    plt.imshow(Spectrum_gt_np, cmap='viridis')
    plt.colorbar()

    output_dir = 'figure_comparision'
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, f'spectrum_comparison_{iteration}.png')
    plt.savefig(file_path)
    plt.close()


class GaussianPointCloudTrainer:
    @dataclass
    class TrainConfig(YAMLWizard):
        dataset_path: str = "dataset"
        val_dataset_json_path: str = ""
        pointcloud_ply_path: str = "scenarios/Bedroom.ply"
        num_iterations: int = 300000
        val_interval: int = 1000
        max_sh_band: int = 3
        frequency: float = 6e9 # 6GHz
        validation: bool = True
        adaptive_stopping_iteration: int = 10000

        feature_learning_rate: float = 1e-3
        Ellipsoid_position_lr: float = 1e-5
        Ellipsoid_position_lr_decay_rate: float = 0.97
        Ellipsoid_position_lr_decay_interval: int = 50
        increase_SH_degree_interval: int = 500.

        Ellipsoid_features_lr_decay_rate: float = 0.97

        log_loss_interval: int = 10           
        log_metrics_interval: int = 100       
        print_metrics_to_console: bool = True 

        log_validation_image: bool = True

        summary_writer_log_dir: str = "logs"

        output_model_dir: Optional[str] = None
        rasterisation_config: GaussianPointCloudRasterisation.GaussianPointCloudRasterisationConfig = GaussianPointCloudRasterisation.GaussianPointCloudRasterisationConfig() # config of Antenna
        adaptive_controller_config: GaussianPointAdaptiveController.GaussianPointAdaptiveControllerConfig = GaussianPointAdaptiveController.GaussianPointAdaptiveControllerConfig()
        Gaussian_Ellipsoid_scene_config: GaussianPointCloudScene.PointCloudSceneConfig = GaussianPointCloudScene.PointCloudSceneConfig() 
        loss_function_config: LossFunction.LossFunctionConfig = LossFunction.LossFunctionConfig()

    def __init__(self, config: TrainConfig, loading_checkpoint: bool = False, sensing: bool = False):
        
        self.config = config
        self.iteration = self.config.num_iterations
        self.loading_checkpoint = loading_checkpoint
        self.sensing = sensing

        print(self.config.frequency)

        # create the log directory if it doesn't exist
        os.makedirs(self.config.summary_writer_log_dir, exist_ok=True)
        if self.config.output_model_dir is None:
            self.config.output_model_dir = self.config.summary_writer_log_dir
            os.makedirs(self.config.output_model_dir, exist_ok=True)
        self.writer = SummaryWriter( 
            log_dir=self.config.summary_writer_log_dir) # tensorboard writer, .event file

        #Load dataset
        validation_index = os.path.join(self.config.dataset_path, "validation_index.txt")
        train_index = os.path.join(self.config.dataset_path, "train_index.txt")

        if self.config.validation:
            self.val_dataset = CSIDataset(index = validation_index, dataset_path=self.config.dataset_path, Mode = 'val',sensing=self.sensing)

        self.train_dataset = CSIDataset( index = train_index, dataset_path=self.config.dataset_path, Mode = 'train',sensing=self.sensing,shuffle=True,random_seed=42)


        self.scene = GaussianPointCloudScene.from_ply(
            self.config.pointcloud_ply_path, config=self.config.Gaussian_Ellipsoid_scene_config)
        self.scene = self.scene.cuda()

        self.adaptive_controller = GaussianPointAdaptiveController(
            config=self.config.adaptive_controller_config,
            writer=self.writer,
            maintained_parameters=GaussianPointAdaptiveController.GaussianPointAdaptiveControllerMaintainedParameters(
                Ellipsoid_position=self.scene.Ellipsoid,
                Ellipsoid_features=self.scene.Ellipsoid_features,
                point_invalid_mask=self.scene.point_invalid_mask,
            ))

        self.rasterisation = GaussianPointCloudRasterisation(
            config=self.config.rasterisation_config,
            backward_valid_point_hook=self.adaptive_controller.update,                                                   
        )
        
        self.loss_function = LossFunction(config=self.config.loss_function_config)
        
        log_dir = self.writer.log_dir
        self.gradient_log_path = os.path.join(log_dir, "gradient_monitoring.log")
        self.gradient_log_file = open(self.gradient_log_path, 'w', buffering=1)
        self._log_gradient(f"{'='*80}")
        self._log_gradient(f"Gradient Monitoring Log (Phase 1: Observation)")
        self._log_gradient(f"Log Directory: {log_dir}")
        self._log_gradient(f"Monitoring Parameters: xyz_position, alpha, Re_SH, Im_SH, coefficient")
        self._log_gradient(f"{'='*80}\n")
        
        self.best_Loss = 0.
        self.best_val_loss = float('inf')
        self.best_val_loss_iteration = -1
        self._checkpoint_dir = os.path.join(self.config.summary_writer_log_dir, "checkpoint")
        os.makedirs(self._checkpoint_dir, exist_ok=True)
        self._best_checkpoint_path = os.path.join(self._checkpoint_dir, "best_checkpoint.tar")
        self._optim_pack = None

    def _log_gradient(self, message):
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        log_line = f"[{timestamp}] {message}"
        self.gradient_log_file.write(log_line + "\n")

    def __del__(self):
        if hasattr(self, 'gradient_log_file'):
            self.gradient_log_file.close()

    def _save_checkpoint(self, iteration, optimizer, position_optimizer, pos_scheduler, features_scheduler, checkpoint_path: Optional[str] = None):
        """
        Save the checkpoint during training
        """

        checkpoint_dir = os.path.join(self.config.summary_writer_log_dir, "checkpoint")
        os.makedirs(checkpoint_dir, exist_ok=True)
        if checkpoint_path is None:
            checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_iter_{iteration}.tar")
        checkpoint = {
            'iteration': iteration,
            'model_state_dict': self.scene.state_dict(), 
            'optimizer_state_dict': optimizer.state_dict(), 
            'position_optimizer_state_dict': position_optimizer.state_dict(),
            'pos_scheduler_state_dict': pos_scheduler.state_dict(),
            'features_scheduler_state_dict': features_scheduler.state_dict(),
            'config': self.config,
            'Ellipsoid': self.scene.Ellipsoid,
            'Ellipsoid_features': self.scene.Ellipsoid_features,
            'Invalid_mask': self.scene.point_invalid_mask,
        }
        tmp_path = checkpoint_path + ".tmp"
        torch.save(checkpoint, tmp_path)
        os.replace(tmp_path, checkpoint_path)
        print(f"Checkpoint saved at {checkpoint_path}")
    
    def _load_checkpoint(self, optimizer, position_optimizer, pos_scheduler, features_scheduler, checkpoint_dir=None, best: bool = False):

        if checkpoint_dir is None:
            checkpoint_dir = os.path.join(self.config.summary_writer_log_dir, "checkpoint")

        if not os.path.exists(checkpoint_dir):
            print(f"Checkpoint does not exist.")
            return 0

        if best:
            checkpoint_path = os.path.join(checkpoint_dir, "best_checkpoint.tar")
            if not os.path.exists(checkpoint_path):
                print(f"Best checkpoint not found: {checkpoint_path}")
                return 0
        else:
            checkpoint_files = [f for f in os.listdir(checkpoint_dir) if f.startswith("checkpoint_iter_") and f.endswith(".tar")]
            if not checkpoint_files:
                print(f"No checkpoint found in {checkpoint_dir}")
                return 0

            checkpoint_files.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
            checkpoint_path = os.path.join(checkpoint_dir, checkpoint_files[-1])

        checkpoint = torch.load(checkpoint_path)
        self.scene.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        position_optimizer.load_state_dict(checkpoint['position_optimizer_state_dict'])
        pos_scheduler.load_state_dict(checkpoint['pos_scheduler_state_dict'])
        features_scheduler.load_state_dict(checkpoint['features_scheduler_state_dict'])
        self.config = checkpoint['config']

        self.scene.Ellipsoid = checkpoint['Ellipsoid']
        self.scene.Ellipsoid_features = checkpoint['Ellipsoid_features']
        self.scene.point_invalid_mask = checkpoint['Invalid_mask']

        print(f"Checkpoint loaded from {checkpoint_path}")
        return checkpoint['iteration']



    def train(self):
        
        
        train_data_loader = torch.utils.data.DataLoader(
            self.train_dataset, batch_size=None, shuffle=False, pin_memory=False, num_workers=0)
        val_data_loader = torch.utils.data.DataLoader(
            self.val_dataset, batch_size=None, shuffle=False, pin_memory=False, num_workers=0)
        train_data_loader_iter = cycle(train_data_loader)
        

        optimizer = torch.optim.Adam(
            [self.scene.Ellipsoid_features], lr=self.config.feature_learning_rate, betas=(0.85, 0.95), eps=1e-10)#1e-10
        
        position_optimizer = torch.optim.Adam(
            [self.scene.Ellipsoid], lr=self.config.Ellipsoid_position_lr, betas=(0.85, 0.95), eps=1e-10)#1e-10 #0.9,0.999

        
        pos_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer=position_optimizer, T_max=float(20000), eta_min=float(1e-5), last_epoch=-1) #1e-5 for Office

        features_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer,
                                                                T_max=float(20000), eta_min=float(1e-5), #1e-5 for Office 
                                                                last_epoch=-1)

        self._optim_pack = {
            "optimizer": optimizer,
            "position_optimizer": position_optimizer,
            "pos_scheduler": pos_scheduler,
            "features_scheduler": features_scheduler,
        }

        current_iteration = 0
        if self.loading_checkpoint:
            current_iteration = self._load_checkpoint(optimizer, position_optimizer, pos_scheduler, features_scheduler)

        for iteration in tqdm(range(current_iteration, self.iteration),         
                              initial=current_iteration,
                              total=self.iteration):
            
            start_time = time.time()
            optimizer.zero_grad()
            position_optimizer.zero_grad()
            Antenna_postiions, Spectrum_gt, spectrum_factors,CSI_gt = next(train_data_loader_iter)
            Rx_position = Antenna_postiions[0,:].to('cuda').to(torch.float32).contiguous()
            Tx_position = Antenna_postiions[1,:].to('cuda').to(torch.float32).contiguous()
            Spectrum_gt = Spectrum_gt.to('cuda').to(torch.float32) #(180*180,)
            spectrum_factors = spectrum_factors.to('cuda').to(torch.float32)
            CSI_gt = CSI_gt.to('cuda')  # (16,)
            
            #check LOS
            LOS = True
            normal_vector = Tx_position - Rx_position
            normal_vector = normal_vector / torch.norm(normal_vector)
            phi = torch.atan2(normal_vector[1], normal_vector[0])
            if phi > torch.pi/2 or phi < -torch.pi/2:
                    LOS = False

            if self.sensing:
                LOS = False
                Rx_position = Tx_position

                    
            Gaussian_Ellipsoid_rasterisation_input = GaussianPointCloudRasterisation.Gaussian_Ellipsoid_Input(
                Ellipsoid_position = self.scene.Ellipsoid,  # Nx3
                Ellipsoid_features = self.scene.Ellipsoid_features, # Nx282(4+3+2+136*2)
                point_invalid_mask = self.scene.point_invalid_mask,
                deg = min ( (iteration // self.config.increase_SH_degree_interval), self.config.max_sh_band  ), # 1
                Rx_position = Rx_position,  # 3
                Tx_position = Tx_position,  # 3
                #Los_info: torch.Tensor  # 1
                frequency = self.config.frequency, # 1
                max_sh_band = self.config.max_sh_band, # 1
                LOS = LOS
            )

            CSI_pred = self.rasterisation(Gaussian_Ellipsoid_rasterisation_input)

            Transform = Signal2Spectrum(self.config.frequency,self.config.rasterisation_config.Rx_row, self.config.rasterisation_config.Rx_col)

            Spectrum_pred = Transform.gen_spectrum(CSI_pred)
            Spectrum_pred = Transform.normalize(Spectrum_pred, spectrum_factors)
            
            torch.cuda.empty_cache()
       
            loss,_ = self.loss_function(
                Spectrum_pred.view(-1), 
                Spectrum_gt, 
                spectrum_factors = spectrum_factors,
                Transform = Transform,
                CSI_gt = CSI_gt,
                CSI_pred = CSI_pred,
                )
            

            loss.backward()
            optimizer.step()
            position_optimizer.step()


            pos_scheduler.step()
            features_scheduler.step()
            

            if iteration % self.config.Ellipsoid_position_lr_decay_interval == 0:

                count = (self.scene.point_invalid_mask == 0).sum().item()
                self.writer.add_scalar(
                    "train/Valid_num", count, iteration)

            
            magnitude_grad_viewspace_on_image = None
            if self.adaptive_controller.input_data is not None:
                self.adaptive_controller.refinement()

            if self.rasterisation.backward_valid_input is not None and iteration % 100 == 0 and iteration > 0:
                self._plot_grad_histogram(self.rasterisation.backward_valid_input, iteration=iteration)

            if iteration % self.config.log_loss_interval == 0:
                self.writer.add_scalar(
                    "train/loss", loss.item(), iteration)
                if self.config.print_metrics_to_console:
                    print(f"train_iteration={iteration};")
                    print(f"train_loss={loss.item()};")

            if iteration % self.config.log_metrics_interval == 0:
                ssim_score = self._compute_ssim(
                    Spectrum_pred=Spectrum_pred.view(-1), Spectrum_gt=Spectrum_gt,Transform=Transform, spectrum_factors=spectrum_factors)
                self.writer.add_scalar(
                    "train/ssim", ssim_score.item(), iteration)
                if self.config.print_metrics_to_console:
                    print(f"train_ssim={ssim_score.item()};")
                    print(f"train_ssim_{iteration}={ssim_score.item()};")

            del Spectrum_gt, Tx_position, Rx_position, Gaussian_Ellipsoid_rasterisation_input, Spectrum_pred, loss, spectrum_factors
            torch.cuda.empty_cache()
            gc.collect()
            # Decide your own frequency.
            # if iteration < 8000: 
            #     if (iteration % self.config.val_interval == 0) or (iteration == 500):
            #         self.validation(val_data_loader, iteration)
            # elif iteration > 8000 and iteration < 14001:
            #     if iteration % 1000 == 0:
            #         self.validation(val_data_loader, iteration)
            # elif iteration == 20000:
            #     self.validation(val_data_loader, iteration)
            
            if (iteration % self.config.val_interval == 0) or (iteration == 500):
                self.validation(val_data_loader, iteration)
        
            if (iteration == self.iteration - 1):
                self._save_checkpoint(iteration, optimizer, position_optimizer, pos_scheduler, features_scheduler)
    
    @staticmethod
    def _easy_cmap(x: torch.Tensor):
        x_rgb = torch.zeros((3, x.shape[0], x.shape[1]), dtype=torch.float32, device=x.device)
        x_rgb[0] = torch.clamp(x, 0, 10) / 10.
        x_rgb[1] = torch.clamp(x - 10, 0, 50) / 50.
        x_rgb[2] = torch.clamp(x - 60, 0, 200) / 200.
        return 1. - x_rgb
        

    @staticmethod
    def _compute_ssim(Spectrum_pred, Spectrum_gt, Transform,spectrum_factors):
        with torch.no_grad():
            N = 1
            C = 1
            H = 180
            W = 180


            Spectrum_gt_denorm = Transform.denormalize(Spectrum_gt,spectrum_factors)
            Spectrum_pred_denorm = Transform.denormalize(Spectrum_pred,spectrum_factors)

            Spectrum_gt_denorm = Transform.dBlize(Spectrum_gt_denorm)
            Spectrum_pred_denorm = Transform.dBlize(Spectrum_pred_denorm)

            Spectrum_gt_dB_norm = (Spectrum_gt_denorm - torch.min(Spectrum_gt_denorm)) / (torch.max(Spectrum_gt_denorm) - torch.min(Spectrum_gt_denorm))
            Spectrum_pred_dB_norm = (Spectrum_pred_denorm - torch.min(Spectrum_gt_denorm)) / (torch.max(Spectrum_gt_denorm) - torch.min(Spectrum_gt_denorm))

            Spectrum_pred_dB_norm  = torch.clamp(Spectrum_pred_dB_norm, min=0.0, max=1.0)

            Spectrum_pred = Spectrum_pred_dB_norm.view(N, C, H, W)
            Spectrum_gt = Spectrum_gt_dB_norm.view(N, C, H, W)

            ssim_score = ssim(Spectrum_pred, Spectrum_gt, data_range=1.0, size_average=True)
            return ssim_score
        
    @staticmethod
    def _compute_lpips(Spectrum_pred, Spectrum_gt, Transform,spectrum_factors,lpips_fn):
        with torch.no_grad():
            N = 1
            C = 1
            H = 180
            W = 180


            Spectrum_gt_denorm = Transform.denormalize(Spectrum_gt,spectrum_factors)
            Spectrum_pred_denorm = Transform.denormalize(Spectrum_pred,spectrum_factors)

            Spectrum_gt_denorm = Transform.dBlize(Spectrum_gt_denorm)
            Spectrum_pred_denorm = Transform.dBlize(Spectrum_pred_denorm)

            Spectrum_gt_dB_norm = (Spectrum_gt_denorm - torch.min(Spectrum_gt_denorm)) / (torch.max(Spectrum_gt_denorm) - torch.min(Spectrum_gt_denorm))
            Spectrum_pred_dB_norm = (Spectrum_pred_denorm - torch.min(Spectrum_gt_denorm)) / (torch.max(Spectrum_gt_denorm) - torch.min(Spectrum_gt_denorm))

            Spectrum_pred_dB_norm  = torch.clamp(Spectrum_pred_dB_norm, min=0.0, max=1.0)

            Spectrum_pred = Spectrum_pred_dB_norm.view(N, C, H, W)
            Spectrum_gt = Spectrum_gt_dB_norm.view(N, C, H, W)


            gt = Spectrum_gt.repeat(1, 3, 1, 1)
            pred = Spectrum_pred.repeat(1, 3, 1, 1)
            # [0,1] -> [-1,1]
            gt = gt * 2 - 1
            pred = pred * 2 - 1
            if torch.cuda.is_available():
                gt = gt.cuda()
                pred = pred.cuda()
                scores = lpips_fn(gt, pred)

            return scores

    def _plot_grad_histogram(self, grad_input: GaussianPointCloudRasterisation.BackwardValidPointHookInput, iteration):
        with torch.no_grad():
            xyz_grad = grad_input.grad_Ellipsoid_position

            feature_grad = grad_input.grad_Ellipsoid_features
            alpha_grad = feature_grad[:, 7]
            Re_grad = feature_grad[:, 9:145]
            Im_grad = feature_grad[:, 145:281]
            coefficient_grad = feature_grad[:, 281:282].squeeze()

            self._log_gradient(f"\n{'='*80}")
            self._log_gradient(f"Iteration {iteration} | GRADIENT STATISTICS")
            self._log_gradient(f"{'='*80}")
            
            xyz_grad_norm = torch.norm(xyz_grad, dim=1)
            self._log_gradient(f"\n📍 XYZ Position Gradient:")
            self._log_gradient(f"  Max:    {xyz_grad_norm.max().item():.8f}")
            self._log_gradient(f"  Mean:   {xyz_grad_norm.mean().item():.8f}")
            self._log_gradient(f"  Median: {xyz_grad_norm.median().item():.8f}")
            self._log_gradient(f"  95%ile: {torch.quantile(xyz_grad_norm, 0.95).item():.8f}")

            alpha_grad_abs = torch.abs(alpha_grad)
            self._log_gradient(f"\n🔵 Alpha Gradient:")
            self._log_gradient(f"  Max:    {alpha_grad_abs.max().item():.8f}")
            self._log_gradient(f"  Mean:   {alpha_grad_abs.mean().item():.8f}")
            self._log_gradient(f"  Median: {alpha_grad_abs.median().item():.8f}")
            self._log_gradient(f"  95%ile: {torch.quantile(alpha_grad_abs, 0.95).item():.8f}")

            Re_grad_norm = torch.norm(Re_grad, dim=1)
            self._log_gradient(f"\n🟢 Re_SH Gradient (136-dim):")
            self._log_gradient(f"  Max:    {Re_grad_norm.max().item():.8f}")
            self._log_gradient(f"  Mean:   {Re_grad_norm.mean().item():.8f}")
            self._log_gradient(f"  Median: {Re_grad_norm.median().item():.8f}")
            self._log_gradient(f"  95%ile: {torch.quantile(Re_grad_norm, 0.95).item():.8f}")

            Im_grad_norm = torch.norm(Im_grad, dim=1)
            self._log_gradient(f"\n🟡 Im_SH Gradient (136-dim):")
            self._log_gradient(f"  Max:    {Im_grad_norm.max().item():.8f}")
            self._log_gradient(f"  Mean:   {Im_grad_norm.mean().item():.8f}")
            self._log_gradient(f"  Median: {Im_grad_norm.median().item():.8f}")
            self._log_gradient(f"  95%ile: {torch.quantile(Im_grad_norm, 0.95).item():.8f}")

            coefficient_grad_abs = torch.abs(coefficient_grad)
            self._log_gradient(f"\n🔴 Coefficient Gradient (CRITICAL):")
            self._log_gradient(f"  Max:    {coefficient_grad_abs.max().item():.8f}")
            self._log_gradient(f"  Mean:   {coefficient_grad_abs.mean().item():.8f}")
            self._log_gradient(f"  Median: {coefficient_grad_abs.median().item():.8f}")
            self._log_gradient(f"  95%ile: {torch.quantile(coefficient_grad_abs, 0.95).item():.8f}")
            
            self._log_gradient(f"{'='*80}\n")

            if iteration % 100 == 0:
                print(f"\n{'='*60}")
                print(f"Gradient Statistics at Iteration {iteration}")
                print(f"{'='*60}")
                print(f"📍 XYZ Position: max={xyz_grad_norm.max():.6f}, 95%ile={torch.quantile(xyz_grad_norm, 0.95):.6f}")
                print(f"🔵 Alpha:        max={alpha_grad_abs.max():.6f}, 95%ile={torch.quantile(alpha_grad_abs, 0.95):.6f}")
                print(f"🟢 Re_SH:        max={Re_grad_norm.max():.6f}, 95%ile={torch.quantile(Re_grad_norm, 0.95):.6f}")
                print(f"🟡 Im_SH:        max={Im_grad_norm.max():.6f}, 95%ile={torch.quantile(Im_grad_norm, 0.95):.6f}")
                print(f"🔴 Coefficient:  max={coefficient_grad_abs.max():.6f}, 95%ile={torch.quantile(coefficient_grad_abs, 0.95):.6f}")
                print(f"{'='*60}\n")


    @staticmethod
    def _plot_value_histogram(scene: GaussianPointCloudScene, writer, iteration, wavelength):
        with torch.no_grad():
            valid_point_cloud = scene.Ellipsoid[scene.point_invalid_mask == 0]
            valid_point_cloud_features = scene.Ellipsoid_features[scene.point_invalid_mask == 0]
            num_valid_points = valid_point_cloud.shape[0] # TO DO
            q = valid_point_cloud_features[:, :4]
            s = valid_point_cloud_features[:, 4:7]
            alpha = valid_point_cloud_features[:, 7:8]
            gamma = valid_point_cloud_features[:, 8:9]
            Re_SH = valid_point_cloud_features[:, 9:145]
            Im_SH = valid_point_cloud_features[:, 145:281]
            writer.add_scalar("value/num_valid_points", num_valid_points, iteration)
            writer.add_histogram("value/q", q, iteration)
            writer.add_histogram("value/s", s, iteration)
            writer.add_histogram("value/alpha", alpha, iteration)
            writer.add_histogram("value/gamma", gamma, iteration)
            writer.add_histogram("value/sigmoid_alpha", torch.sigmoid(alpha), iteration)
            writer.add_histogram("value/sigmoid_gamma", torch.sigmoid(gamma)* wavelength, iteration)
            writer.add_histogram("value/Re_SH", Re_SH, iteration)
            writer.add_histogram("value/Im_SH", Im_SH, iteration)

    def validation(self, val_data_loader, iteration):
        with torch.no_grad():
            total_loss = 0.0
            total_ssim_score = 0.0
            total_inference_time = 0.0
            max_loss = 0
            all_ssim = []
            all_ae = []
            for idx, val_data in enumerate(tqdm(val_data_loader)):
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                Antenna_postiions, Spectrum_gt, spectrum_factors,CSI_gt = val_data
                
                Rx_position = Antenna_postiions[0,:].to('cuda').to(torch.float32).contiguous()
                Tx_position = Antenna_postiions[1,:].to('cuda').to(torch.float32).contiguous()
                Spectrum_gt = Spectrum_gt.to('cuda').to(torch.float32) #(180*180,)
                spectrum_factors = spectrum_factors.to('cuda').to(torch.float32)
                CSI_gt = CSI_gt.to('cuda')  # (16,)

                #check LOS
                LOS = True
                normal_vector = Tx_position - Rx_position
                normal_vector = normal_vector / torch.norm(normal_vector)
                phi = torch.atan2(normal_vector[1], normal_vector[0])
                if phi > torch.pi/2 or phi < -torch.pi/2:
                        LOS = False

                Gaussian_Ellipsoid_rasterisation_input = GaussianPointCloudRasterisation.Gaussian_Ellipsoid_Input(
                    Ellipsoid_position = self.scene.Ellipsoid,  # Nx3
                    Ellipsoid_features = self.scene.Ellipsoid_features, # Nx282(4+3+2+136*2)
                    point_invalid_mask = self.scene.point_invalid_mask,
                    deg = min ( (iteration // self.config.increase_SH_degree_interval), self.config.max_sh_band  ), # 1
                    Rx_position = Rx_position,  # 3
                    Tx_position = Tx_position,  # 3
                    frequency = self.config.frequency, # 1
                    max_sh_band = self.config.max_sh_band, # 1
                    LOS = LOS
                )
                start_event.record()
                CSI_pred = self.rasterisation(Gaussian_Ellipsoid_rasterisation_input)

                Transform = Signal2Spectrum(self.config.frequency,self.config.rasterisation_config.Rx_row, self.config.rasterisation_config.Rx_col)

                Spectrum_pred = Transform.gen_spectrum(CSI_pred)
                Spectrum_pred = Transform.normalize(Spectrum_pred, spectrum_factors)

                end_event.record()
                torch.cuda.synchronize()
                time_taken = start_event.elapsed_time(end_event)
                print("time_taken",time_taken)
                total_inference_time += time_taken

                loss,loss_gain = self.loss_function(
                    Spectrum_pred.view(-1), 
                    Spectrum_gt, 
                    spectrum_factors,
                    Transform = Transform,
                    CSI_gt = CSI_gt,
                    CSI_pred = CSI_pred,
                    )
                
                ssim_score = self._compute_ssim(
                    Spectrum_pred=Spectrum_pred.view(-1),
                    Spectrum_gt=Spectrum_gt,
                    Transform=Transform,
                    spectrum_factors=spectrum_factors)
                
                print("SSIM_score",ssim_score.item())
                all_ssim.append(ssim_score.item())
                all_ae.append(loss_gain.item()/2)
                total_loss += loss_gain.item()/2
                total_ssim_score += ssim_score.item()

            np.savetxt(os.path.join(self.config.summary_writer_log_dir, 'all_ssim.txt'), all_ssim, fmt='%.4f')
            np.savetxt(os.path.join(self.config.summary_writer_log_dir, 'all_MAE.txt'), all_ae, fmt='%.4f')

            average_inference_time = total_inference_time / len(val_data_loader)
            mean_loss = total_loss / len(val_data_loader)
            mean_ssim_score = total_ssim_score / len(val_data_loader)
            self.writer.add_scalar(
                "val/loss", mean_loss, iteration)
            self.writer.add_scalar(
                "val/ssim_mean", mean_ssim_score, iteration)
            self.writer.add_scalar(
                "val/ssim_median", np.median(all_ssim), iteration)
            self.writer.add_scalar(
                "val/inference_time", average_inference_time, iteration)
            self.writer.add_scalar(
                "val/max_loss", max_loss, iteration)
            if self.config.print_metrics_to_console:
                print(f"val_loss={mean_loss};")
                print(f"val_ssim={mean_ssim_score};")
                print(f"val_ssim_{iteration}={mean_ssim_score};")
                print(f"val_inference_time={average_inference_time};")

            if mean_loss < self.best_val_loss:
                self.best_val_loss = float(mean_loss)
                self.best_val_loss_iteration = int(iteration)
                if self._optim_pack is None:
                    print("Warning: self._optim_pack is None; skip saving best_checkpoint")
                else:
                    self._save_checkpoint(
                        iteration,
                        self._optim_pack["optimizer"],
                        self._optim_pack["position_optimizer"],
                        self._optim_pack["pos_scheduler"],
                        self._optim_pack["features_scheduler"],
                        checkpoint_path=self._best_checkpoint_path,
                    )

    def evalmode(self, config_yaml_path=None):
        with torch.no_grad():

            if config_yaml_path is not None and os.path.exists(config_yaml_path):
                config_save_path = os.path.join(
                    self.config.summary_writer_log_dir, 
                    os.path.basename(config_yaml_path)
                )
                shutil.copy2(config_yaml_path, config_save_path)
                print(f"Configuration file copied to: {config_save_path}")
            else:
                print("Warning: Configuration file path not provided or does not exist.")

            lpips_fn = lpips.LPIPS(net='alex')
            if torch.cuda.is_available():
                lpips_fn = lpips_fn.cuda()

            optimizer = torch.optim.Adam(
                [self.scene.Ellipsoid_features], lr=self.config.feature_learning_rate, betas=(0.9, 0.999), eps=1e-15)
        
            position_optimizer = torch.optim.Adam(
                [self.scene.Ellipsoid], lr=self.config.Ellipsoid_position_lr, betas=(0.9, 0.999), eps=1e-15)
            
            pos_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer=position_optimizer, T_max=float(20000), eta_min=float(1e-6), last_epoch=-1)

            features_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer,
                                                                    T_max=float(20000), eta_min=float(1e-6),
                                                                    last_epoch=-1)

            iteration = 0
            
            if self.loading_checkpoint:
                iteration = self._load_checkpoint(optimizer, position_optimizer, pos_scheduler, features_scheduler, best=False)

            val_data_loader = torch.utils.data.DataLoader(self.val_dataset, batch_size=None, shuffle=False, pin_memory=False, num_workers=0)

            if self.sensing:
                validation_index_path = os.path.join(self.config.dataset_path, "validation_index.txt")
                CSI_recording_path = os.path.join(self.config.dataset_path, 'CSI_recording','communication','CSI_recording.npy')

                array = np.load(CSI_recording_path)

                indices = []
                with open(validation_index_path, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if line.startswith('spectrum'):
                            idx = int(line.replace('spectrum', ''))
                            indices.append(idx)

                indices = np.array(indices, dtype=int)

                selected_array = array[indices]
                
                CSI_tensor = torch.from_numpy(selected_array).to('cuda').to(torch.complex64)
                CSI_tensor = CSI_tensor.squeeze()
            else:

                CSI_recording_path = os.path.join(self.config.dataset_path, 'CSI_recording_validation','CSI_recording.npy')

                CSI_array = np.load(CSI_recording_path)
                CSI_tensor = torch.from_numpy(CSI_array).to('cuda').to(torch.complex64)
                
                print(f"Loaded CSI data from validation folder: {CSI_tensor.shape}")

            total_loss = 0.0
            total_ssim_score = 0.0
            total_inference_time = 0.0
            total_raster_squeeze_time = 0.0
            raster_squeeze_count = 0
            min_time = 1000000000
            all_ssim = []
            all_RMSE_gain = []
            all_NMSE_gain = []
            all_MAE_gain = []
            all_NMAE_gain = []
            all_lpips = []

            all_peak_memory_allocated_mib = []
            all_peak_memory_reserved_mib = []
            all_incremental_peak_memory_mib = []

            for idx, val_data in enumerate(tqdm(val_data_loader)):

                torch.cuda.synchronize()
                baseline_memory = torch.cuda.memory_allocated()

                torch.cuda.reset_peak_memory_stats()


                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                Antenna_postiions, Spectrum_gt, spectrum_factors, CSI_gt = val_data

                Rx_position = Antenna_postiions[0,:].to('cuda').to(torch.float32).contiguous()
                Tx_position = Antenna_postiions[1,:].to('cuda').to(torch.float32).contiguous()
                Spectrum_gt = Spectrum_gt.to('cuda').to(torch.float32) #(180*180,)
                spectrum_factors = spectrum_factors.to('cuda').to(torch.float32)
                CSI_gt = CSI_gt.to('cuda')  # (16,)
                
                #check LOS
                LOS = True
                normal_vector = Tx_position - Rx_position
                normal_vector = normal_vector / torch.norm(normal_vector)
                phi = torch.atan2(normal_vector[1], normal_vector[0])
                if phi > torch.pi/2 or phi < -torch.pi/2:
                        LOS = False
                

                Gaussian_Ellipsoid_rasterisation_input = GaussianPointCloudRasterisation.Gaussian_Ellipsoid_Input(
                    Ellipsoid_position = self.scene.Ellipsoid,  # Nx3
                    Ellipsoid_features = self.scene.Ellipsoid_features, # Nx282(4+3+2+136*2)
                    point_invalid_mask = self.scene.point_invalid_mask,
                    deg = min ( (iteration // self.config.increase_SH_degree_interval), self.config.max_sh_band  ), # 1
                    Rx_position = Rx_position,  # 3
                    Tx_position = Tx_position,  # 3
                    #Los_info: torch.Tensor  # 1
                    frequency = self.config.frequency, # 1
                    max_sh_band = self.config.max_sh_band, # 1
                    LOS = LOS
                )
                start_event.record()
                # raster_start_event = torch.cuda.Event(enable_timing=True)
                # raster_end_event = torch.cuda.Event(enable_timing=True)
                # raster_start_event.record()
                CSI_pred = self.rasterisation(Gaussian_Ellipsoid_rasterisation_input)

                CSI_pred = CSI_pred.squeeze()
                # raster_end_event.record()
                # torch.cuda.synchronize()
                # total_raster_squeeze_time += raster_start_event.elapsed_time(raster_end_event)
                # raster_squeeze_count += 1
                gain_pred = (torch.abs(CSI_pred.conj().T @ CSI_pred)).squeeze()

                gain_pred_dB = -10 * torch.log10(gain_pred)

                gain_gt = (torch.abs(CSI_tensor[idx].conj().T @ CSI_tensor[idx,:])).squeeze()

                assert torch.equal(CSI_tensor[idx], CSI_gt), "CSI_gt and CSI_tensor[idx] should be the same"

                gain_gt_dB = -10 * torch.log10(gain_gt)

                RMSE_gain = (gain_pred_dB - gain_gt_dB) ** 2

                NMAE_gain = torch.mean(torch.abs(gain_gt_dB))

                NMSE_gain =  torch.abs(gain_pred_dB - gain_gt_dB) ** 2 / torch.abs(gain_gt_dB) ** 2

                MAE_gain = torch.mean(torch.abs(gain_pred_dB - gain_gt_dB))

                Transform = Signal2Spectrum(self.config.frequency,self.config.rasterisation_config.Rx_row, self.config.rasterisation_config.Rx_col)

                Spectrum_pred = Transform.gen_spectrum(CSI_pred)
                Spectrum_pred = Transform.normalize(Spectrum_pred, spectrum_factors)


                end_event.record()
                torch.cuda.synchronize()
                time_taken = start_event.elapsed_time(end_event)
                print("time_taken",time_taken)

                peak_allocated = torch.cuda.max_memory_allocated()
                peak_reserved = torch.cuda.max_memory_reserved()

                peak_allocated_mib = peak_allocated / (1024 ** 2)
                peak_reserved_mib = peak_reserved / (1024 ** 2)

                incremental_peak_mib = max(
                    0.0,
                    (peak_allocated - baseline_memory) / (1024 ** 2)
                )

                all_peak_memory_allocated_mib.append(peak_allocated_mib)
                all_peak_memory_reserved_mib.append(peak_reserved_mib)
                all_incremental_peak_memory_mib.append(incremental_peak_mib)

                print(
                    f"[sample {idx}] "
                    f"incremental_peak={incremental_peak_mib:.2f} MiB, "
                    f"absolute_peak_allocated={peak_allocated_mib:.2f} MiB, "
                    f"absolute_peak_reserved={peak_reserved_mib:.2f} MiB"
                )

                if min_time > time_taken:
                    min_time = time_taken


                total_inference_time += time_taken

                loss, loss_gain = self.loss_function(
                    Spectrum_pred.view(-1), 
                    Spectrum_gt, 
                    spectrum_factors,
                    Transform = Transform,
                    CSI_gt = CSI_gt,
                    CSI_pred = CSI_pred,
                    )
                ssim_score = self._compute_ssim(
                    Spectrum_pred=Spectrum_pred.view(-1),
                    Spectrum_gt=Spectrum_gt,
                    Transform=Transform,
                    spectrum_factors=spectrum_factors)

                lpips_score = self._compute_lpips(
                    Spectrum_pred=Spectrum_pred.view(-1),
                    Spectrum_gt=Spectrum_gt,
                    Transform=Transform,
                    spectrum_factors=spectrum_factors,
                    lpips_fn=lpips_fn)
                
                print("SSIM_score",ssim_score.item())
                all_lpips.append(lpips_score.item())
                all_ssim.append(ssim_score.item())
                all_RMSE_gain.append(RMSE_gain.item())
                all_MAE_gain.append(MAE_gain.item())
                all_NMSE_gain.append(NMSE_gain.item())
                all_NMAE_gain.append(NMAE_gain.item())
                total_loss += loss_gain.item()
                total_ssim_score += ssim_score.item()


                del (
                    Antenna_postiions,
                    Spectrum_gt,
                    spectrum_factors,
                    CSI_gt,
                    Rx_position,
                    Tx_position,
                    Gaussian_Ellipsoid_rasterisation_input,
                    CSI_pred,
                    Spectrum_pred,
                    Transform,
                    loss,
                    loss_gain,
                    ssim_score,
                    lpips_score,
                )

            
            np.savetxt(os.path.join(self.config.summary_writer_log_dir, 'all_ssim.txt'), all_ssim, fmt='%.4f')
            np.savetxt(os.path.join(self.config.summary_writer_log_dir, 'all_lpips.txt'), all_lpips, fmt='%.4f')
            np.savetxt(os.path.join(self.config.summary_writer_log_dir, 'all_RMSE_gain.txt'), all_RMSE_gain, fmt='%.4f')
            np.savetxt(os.path.join(self.config.summary_writer_log_dir, 'all_NMSE_gain.txt'), all_NMSE_gain, fmt='%.4f')
            np.savetxt(os.path.join(self.config.summary_writer_log_dir, 'all_NMAE_gain.txt'), all_NMAE_gain, fmt='%.4f')
            np.savetxt(os.path.join(self.config.summary_writer_log_dir, 'all_MAE_gain.txt'), all_MAE_gain, fmt='%.4f')

            memory_result = np.column_stack([
            np.arange(len(all_incremental_peak_memory_mib)),
            all_incremental_peak_memory_mib,
            all_peak_memory_allocated_mib,
            all_peak_memory_reserved_mib,
            ])

            np.savetxt(
                os.path.join(
                    self.config.summary_writer_log_dir,
                    "peak_memory_per_spectrum_mib.txt"
                ),
                memory_result,
                fmt=["%d", "%.2f", "%.2f", "%.2f"],
                header=(
                    "sample_index "
                    "incremental_peak_MiB "
                    "absolute_peak_allocated_MiB "
                    "absolute_peak_reserved_MiB"
                ),
            )

            print(
                "Spectrum generation peak memory: "
                f"mean={np.mean(all_incremental_peak_memory_mib):.2f} MiB, "
                f"max={np.max(all_incremental_peak_memory_mib):.2f} MiB, "
                f"median={np.median(all_incremental_peak_memory_mib):.2f} MiB"
            )

            mean_loss = total_loss / len(val_data_loader)
            # mean_raster_squeeze_time = total_raster_squeeze_time / max(raster_squeeze_count, 1)
            mean_inference_time = total_inference_time / len(val_data_loader)

            NMAE = sum(all_MAE_gain)/sum(all_NMAE_gain)

            if self.config.print_metrics_to_console:
                print(f"val_loss={mean_loss/2};")
                print(f"val_median_ssim={np.median(all_ssim)};")
                print(f"val_NMAE_gain={NMAE};")
                print(f"val_mean_MAE_gain={np.mean(all_MAE_gain)} dB;")
                print(f"min_inference_time={min_time};")
                print(f"avg_inference_time={mean_inference_time};")
# %%
