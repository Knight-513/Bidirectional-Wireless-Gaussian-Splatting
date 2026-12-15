import numpy as np
import torch
from dataclasses import dataclass
from .Forward_backward import GaussianPointCloudRasterisation
from torch.utils.tensorboard import SummaryWriter
from dataclass_wizard import YAMLWizard
from typing import Optional
import taichi as ti
import taichi.math as tm
import matplotlib.pyplot as plt
from utils_taichi import Scale_matrix_from_scale_feature,rotation_matrix_from_quaternion

@ti.func
def box_muller_transform(u1, u2):
    z1 = 1*ti.sqrt(-2 * ti.log(u1)) * ti.cos(2 * 3.141592653589 * u2)
    z2 = 1*ti.sqrt(-2 * ti.log(u1)) * ti.sin(2 * 3.141592653589 * u2)
    return z1, z2

@ti.kernel
def sample_from_point(
    Ellipsoid_position: ti.types.ndarray(ti.f32, ndim=2),  # (M, 3)
    Ellipsoid_features: ti.types.ndarray(ti.f32, ndim=2),  # (M, 281)
    sample_result: ti.types.ndarray(ti.f32, ndim=2),  # (M, 3)
):
    for idx in range(Ellipsoid_position.shape[0]):

        q = tm.vec4([Ellipsoid_features[idx, offset] for offset in ti.static(range(4))])
        q = q/q.norm()  # Activation of quaternion
        s = tm.vec3([Ellipsoid_features[idx, offset] for offset in ti.static(range(4,7))])
        s = tm.exp(s)     # Activation of scale
        R = rotation_matrix_from_quaternion(q) # Rotation matrix of Cov
        S = Scale_matrix_from_scale_feature(s) # Scale matrix of Cov

        u1 = ti.random()
        u2 = ti.random()
        u3 = ti.random()
        u4 = ti.random()
        z1, z2 = box_muller_transform(u1, u2)
        z3, _ = box_muller_transform(u3, u4)

        base = tm.vec3([z1, z2, z3])

        Ellipsoid_position_temp = tm.vec3([Ellipsoid_position[idx, offset] for offset in ti.static(range(3))])

        position_after_densification = Ellipsoid_position_temp + R @ S @ base

        sample_result[idx, 0] = position_after_densification[0]
        sample_result[idx, 1] = position_after_densification[1]
        sample_result[idx, 2] = position_after_densification[2]

def softplus(x):

    return torch.log1p(torch.exp(x))
   

class GaussianPointAdaptiveController:
    """
    For simplicity, I set the size of point cloud to be fixed during training. an extra mask is used to indicate whether a point is invalid or not.
    When initialising, the input point cloud is concatenated with extra points filled with zero. The mask is concatenated with extra True.
    When densifying and splitting points, new points are assigned to locations of invalid points.
    When removing points, we just set the mask to True.
    """
    @dataclass
    class GaussianPointAdaptiveControllerConfig(YAMLWizard):
        num_iterations_warm_up: int = 500
        num_iterations_densify: int = 100

        transparent_alpha_threshold: float = -0.5

        # TODO: find out a proper threshold
        densification_2D_position_gradient_threshold: float = 6e-6
        densification_2D_position_avg_gradient_threshold: float = 1e3
        densification_multi_frame_2D_position_gradient_threshold: float = 1e3
        densification_multi_frame_position_gradients_threshold: float = 1e3
        ###
        too_big_threshold: float = 0.3 
        ###
        densification_multi_frame_csi_gradient_threshold: float = 1e-5
        ###
        gradient_decay_rate: float = 1.0
        ###
        gaussian_split_factor_phi: float = 1.5
        num_iterations_reset_alpha: int = 3000
        reset_alpha_value: float = 3.0
        decay_value: float = 0.99
        decay_interval: int = 1000
        under_reconstructed_move_factor: float = 100.0
        under_reconstructed_threshold: float = 3e-6
        enable_ellipsoid_offset: bool = False
        enable_sample_from_point: bool = True

    @dataclass
    class GaussianPointAdaptiveControllerMaintainedParameters:
        Ellipsoid_position: torch.Tensor  # shape: [num_points, 3]
        # shape: [num_points, num_features], num_features is 56
        Ellipsoid_features: torch.Tensor
        # shape: [num_points], dtype: int8 because taichi doesn't support bool type
        point_invalid_mask: torch.Tensor

    @dataclass
    class GaussianPointAdaptiveControllerDensifyPointInfo:
        will_be_remove_id: torch.Tensor # shape: [pruning_point]
        densify_point_id: torch.Tensor # shape: [num_points_to_densify]
        densify_point_position_before_optimization: torch.Tensor # shape: [num_points_to_densify, 3]
        densify_size_reduction_factor: torch.Tensor # shape: [num_points_to_densify]
        densify_point_grad_position: torch.Tensor # shape: [num_points_to_densify, 3]

        

    def __init__(self,
                 config: GaussianPointAdaptiveControllerConfig,
                 writer: torch.utils.tensorboard.SummaryWriter,
                 maintained_parameters: GaussianPointAdaptiveControllerMaintainedParameters):
        self.iteration_counter = -1
        self.config = config
        self.maintained_parameters = maintained_parameters
        self.input_data = None
        self.writer = writer
        self.densify_point_info: Optional[GaussianPointAdaptiveController.GaussianPointAdaptiveControllerDensifyPointInfo] = None
        
        import os
        log_dir = writer.log_dir
        self.diagnostic_log_path = os.path.join(log_dir, "adaptive_controller_diagnostic.log")
        self.log_file = open(self.diagnostic_log_path, 'w', buffering=1)
        self._log(f"{'='*80}")
        self._log(f"Adaptive Controller Diagnostic Log")
        self._log(f"Log Directory: {log_dir}")
        self._log(f"{'='*80}\n")

        self.accumulated_num_in_range= torch.zeros_like(
             self.maintained_parameters.Ellipsoid_position[:, 0], dtype=torch.int32)
        
        self.accumulated_num_in_range_related= torch.zeros_like(
             self.maintained_parameters.Ellipsoid_position[:, 0], dtype=torch.int32)
        
        self.accumulated_num_in_range_target= torch.zeros_like(
             self.maintained_parameters.Ellipsoid_position[:, 0], dtype=torch.int32)
        
        self.accumulated_2D_position_gradients = torch.zeros_like(
            self.maintained_parameters.Ellipsoid_position[:, 0], dtype=torch.float32)
        
        self.accumulated_position_gradients = torch.zeros_like(
            self.maintained_parameters.Ellipsoid_position, dtype=torch.float32)
        
        self.accumulated_position_gradients_norm = torch.zeros_like(
            self.maintained_parameters.Ellipsoid_position[:, 0], dtype=torch.float32)

        self.figure, self.ax = plt.subplots() # plt must be in main thread, it sucks
        self.has_plot = False

    def _log(self, message):
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        log_line = f"[{timestamp}] {message}"
        self.log_file.write(log_line + "\n")

    def __del__(self):
        
        if hasattr(self, 'log_file'):
            self.log_file.close()


    def update(self, input_data: GaussianPointCloudRasterisation.BackwardValidPointHookInput):
        self.iteration_counter += 1
        with torch.no_grad():
            self.accumulated_num_in_range[input_data.point_id_in_range] += 1

            self.accumulated_num_in_range_related[input_data.point_id_in_range] += input_data.num_related_Ellipsoids

            self.accumulated_num_in_range_target[input_data.point_id_in_range_csi] += 1

            grad_uv_norm = input_data.magnitude_grad_uv

            self.accumulated_2D_position_gradients *= self.config.gradient_decay_rate
            self.accumulated_2D_position_gradients[input_data.point_id_in_range] += grad_uv_norm

            self.accumulated_position_gradients *= self.config.gradient_decay_rate
            self.accumulated_position_gradients[input_data.point_id_in_range] += input_data.grad_Ellipsoid_position

            self.accumulated_position_gradients_norm *= self.config.gradient_decay_rate
            self.accumulated_position_gradients_norm[input_data.point_id_in_range] += input_data.grad_Ellipsoid_position.norm(dim=1)

            multi_frame_average_accumulated_2D_position_gradient = self.accumulated_2D_position_gradients / self.accumulated_num_in_range 
            multi_frame_average_accumulated_2D_position_gradient[torch.isnan(multi_frame_average_accumulated_2D_position_gradient)|torch.isinf(multi_frame_average_accumulated_2D_position_gradient)] = 0

            non_zero_elements = multi_frame_average_accumulated_2D_position_gradient[multi_frame_average_accumulated_2D_position_gradient != 0]
            if non_zero_elements.numel() > 0:
                print(f"\n multi_frame_average_accumulated_2D_position_gradient: \n", torch.max(non_zero_elements), torch.median(non_zero_elements), torch.mean(non_zero_elements))
                if self.iteration_counter % 100 == 0:  
                    self._log(f"Iter {self.iteration_counter} | 2D Gradient Stats (with decay_rate={self.config.gradient_decay_rate}): "
                             f"max={torch.max(non_zero_elements).item():.8f}, "
                             f"median={torch.median(non_zero_elements).item():.8f}, "
                             f"mean={torch.mean(non_zero_elements).item():.8f}, "
                             f"num_nonzero={non_zero_elements.numel()}")
            else:
                print("\n multi_frame_average_accumulated_2D_position_gradient: \n", "No Zero Element")

            multi_frame_average_accumulated_3D_position_gradient = self.accumulated_position_gradients_norm / self.accumulated_num_in_range_target
            multi_frame_average_accumulated_3D_position_gradient[torch.isnan(multi_frame_average_accumulated_3D_position_gradient)|torch.isinf(multi_frame_average_accumulated_3D_position_gradient)] = 0


            non_zero_elements = multi_frame_average_accumulated_3D_position_gradient[multi_frame_average_accumulated_3D_position_gradient != 0]
            if non_zero_elements.numel() > 0:
                print(f"\n multi_frame_average_accumulated_3D_position_gradient: \n", torch.max(non_zero_elements), torch.median(non_zero_elements), torch.mean(non_zero_elements))
                if self.iteration_counter % 100 == 0:
                    self._log(f"Iter {self.iteration_counter} | 3D Gradient Stats: "
                             f"max={torch.max(non_zero_elements).item():.8f}, "
                             f"median={torch.median(non_zero_elements).item():.8f}, "
                             f"mean={torch.mean(non_zero_elements).item():.8f}, "
                             f"num_nonzero={non_zero_elements.numel()}")
            else:
                print("\n multi_frame_average_accumulated_3D_position_gradient: \n", "No Zero Element")

            check_Ellipsoid_features = torch.exp(self.maintained_parameters.Ellipsoid_features[self.maintained_parameters.point_invalid_mask == 0, 4:7])

            ##print(f"\n check_exp_S: \n", torch.max(check_Ellipsoid_features), torch.median(check_Ellipsoid_features), torch.mean(check_Ellipsoid_features))

            check_coefficient = softplus(self.maintained_parameters.Ellipsoid_features[self.maintained_parameters.point_invalid_mask == 0,281]) 

            self.writer.add_scalar(
                "Adaptive/checking_S", torch.max(check_Ellipsoid_features).item(), self.iteration_counter)
            self.writer.add_scalar(
                "Adaptive/checking_coefficient", torch.max(check_coefficient).item(), self.iteration_counter)
            
            del multi_frame_average_accumulated_2D_position_gradient,multi_frame_average_accumulated_3D_position_gradient, check_Ellipsoid_features

            if self.iteration_counter < self.config.num_iterations_warm_up:
                pass
            elif self.iteration_counter % self.config.num_iterations_densify == 0:
                self._find_densify_points(input_data)
                self.input_data = input_data

    def refinement(self):
        with torch.no_grad():
            if self.iteration_counter < self.config.num_iterations_warm_up:
                return
            if self.iteration_counter % self.config.num_iterations_densify == 0:
                self._add_densify_points()

                self.accumulated_num_in_range= torch.zeros_like(
                    self.maintained_parameters.Ellipsoid_position[:, 0], dtype=torch.int32)
                
                self.accumulated_num_in_range_related= torch.zeros_like(
                    self.maintained_parameters.Ellipsoid_position[:, 0], dtype=torch.int32)
                
                self.accumulated_num_in_range_target= torch.zeros_like(
                    self.maintained_parameters.Ellipsoid_position[:, 0], dtype=torch.int32)
                
                self.accumulated_2D_position_gradients = torch.zeros_like(
                    self.maintained_parameters.Ellipsoid_position[:, 0], dtype=torch.float32)
                
                self.accumulated_position_gradients = torch.zeros_like(
                    self.maintained_parameters.Ellipsoid_position, dtype=torch.float32)
                
                self.accumulated_position_gradients_norm = torch.zeros_like(
                    self.maintained_parameters.Ellipsoid_position[:, 0], dtype=torch.float32)
                
                
                self._log(f"\n{'='*80}")
                self._log(f"Iter {self.iteration_counter} | GRADIENT RESET - All accumulated gradients cleared")
                self._log(f"{'='*80}")
                
                if self.iteration_counter % self.config.decay_interval == 0:
                    old_threshold_2D = self.config.densification_multi_frame_2D_position_gradient_threshold
                    old_threshold_3D = self.config.densification_multi_frame_position_gradients_threshold
                    
                    self.config.densification_multi_frame_position_gradients_threshold *= self.config.decay_value
                    self.config.densification_multi_frame_2D_position_gradient_threshold *= self.config.decay_value
                    
                    self._log(f"\n{'='*80}")
                    self._log(f"Iter {self.iteration_counter} | THRESHOLD DECAY (every {self.config.decay_interval} iters)")
                    self._log(f"  📉 2D Threshold: {old_threshold_2D:.8f} -> {self.config.densification_multi_frame_2D_position_gradient_threshold:.8f} "
                             f"(decay rate: {self.config.decay_value})")
                    self._log(f"  📉 3D Threshold: {old_threshold_3D:.8f} -> {self.config.densification_multi_frame_position_gradients_threshold:.8f}")
                    self._log(f"{'='*80}\n")
                    
            self.input_data = None

    def _find_densify_points(self, input_data: GaussianPointCloudRasterisation.BackwardValidPointHookInput):
        """ find points to densify, it should happened in backward pass before optimiser step.
        so that the original point values are recorded, and when a point is cloned/split, the
        two points are not the same.

        Args:
            input_data (GaussianPointCloudRasterisation.BackwardValidPointHookInput): input
        """
        Ellipsoid_position = self.maintained_parameters.Ellipsoid_position
        Ellipsoid_features = self.maintained_parameters.Ellipsoid_features
        point_id_list = torch.arange(Ellipsoid_position.shape[0], device=Ellipsoid_position.device)
        point_id_in_range: torch.Tensor = input_data.point_id_in_range
        num_related_Ellipsoid: torch.Tensor = input_data.num_related_Ellipsoids

        point_alpha = Ellipsoid_features[:, 7]  # alpha before sigmoid
        nan_mask = torch.isnan(Ellipsoid_features).any(dim=1)
        transparent_point_mask = ((point_alpha < self.config.transparent_alpha_threshold) | nan_mask) & \
            (self.maintained_parameters.point_invalid_mask == 0)
        
        will_be_remove_mask = transparent_point_mask
        
        
        point_S = torch.max(torch.exp(self.maintained_parameters.Ellipsoid_features[:, 4:7]), dim = 1).values
        

        too_big_mask = ( (point_S > self.config.too_big_threshold) | torch.isnan(point_S)) & (self.maintained_parameters.point_invalid_mask == 0)

        #print("\n", too_big_mask.sum().item(), "points are too big, with max S value: ")

        will_be_remove_mask |= too_big_mask

        will_be_remove_id = point_id_list[will_be_remove_mask]


        ## 2D gradient
        multi_frame_average_accumulated_2D_position_gradient = self.accumulated_2D_position_gradients / self.accumulated_num_in_range

        multi_frame_average_accumulated_2D_position_gradient[torch.isnan(multi_frame_average_accumulated_2D_position_gradient)|torch.isinf(multi_frame_average_accumulated_2D_position_gradient)] = 0

        multi_frame_densify_mask = multi_frame_average_accumulated_2D_position_gradient > self.config.densification_multi_frame_2D_position_gradient_threshold
        # print("\n multi_frame_average_accumulated_2D_position_gradient: ", torch.max(multi_frame_average_accumulated_2D_position_gradient))
        num_to_densify_multi_frame_viewspace = multi_frame_densify_mask.sum().item()

        ## 3D gradient
        multi_frame_average_position_gradients_norm = self.accumulated_position_gradients_norm / self.accumulated_num_in_range_target

        multi_frame_average_position_gradients_norm[torch.isnan(multi_frame_average_position_gradients_norm)|torch.isinf(multi_frame_average_position_gradients_norm)] = 0

        multi_frame_densify_mask |= (multi_frame_average_position_gradients_norm > self.config.densification_multi_frame_position_gradients_threshold)

        num_to_densify_multi_frame_3D_norm = multi_frame_densify_mask.sum().item() - num_to_densify_multi_frame_viewspace

        to_densify_mask =  multi_frame_densify_mask & (~will_be_remove_mask)
        num_merged_densify = to_densify_mask.sum().item()

        #print(f"\nnum_to_densify_multi_frame_viewspace: {num_to_densify_multi_frame_viewspace}, num_to_densify_multi_frame_3D_norm: {num_to_densify_multi_frame_3D_norm}")
        
        if num_merged_densify > 0:
            densify_gradients_2D = multi_frame_average_accumulated_2D_position_gradient[to_densify_mask]
            densify_gradients_3D = multi_frame_average_position_gradients_norm[to_densify_mask]
            self._log(f"\nDensify Points Gradient Distribution:")
            self._log(f"  2D: min={densify_gradients_2D.min().item():.8f}, "
                     f"median={densify_gradients_2D.median().item():.8f}, "
                     f"max={densify_gradients_2D.max().item():.8f}")
            self._log(f"  3D: min={densify_gradients_3D.min().item():.8f}, "
                     f"median={densify_gradients_3D.median().item():.8f}, "
                     f"max={densify_gradients_3D.max().item():.8f}")

        self.writer.add_scalar(
                "Adaptive/multi_2D", num_to_densify_multi_frame_viewspace, self.iteration_counter)
        self.writer.add_scalar(
                "Adaptive/multi_3D_norm", num_to_densify_multi_frame_3D_norm, self.iteration_counter)
        self.writer.add_scalar(
                "Adaptive/will_be_remove_mask", will_be_remove_mask.sum().item(), self.iteration_counter)


        densify_point_id = point_id_list[to_densify_mask]

        densify_point_position_before_optimization = Ellipsoid_position[densify_point_id]

        densify_point_grad_position = self.accumulated_position_gradients[densify_point_id] / self.accumulated_num_in_range[densify_point_id].unsqueeze(-1) ############



        densify_point_grad_position[torch.isnan(densify_point_grad_position)] = 0
        densify_size_reduction_factor = torch.zeros_like(densify_point_id, dtype=torch.float32, device='cuda')


        over_reconstructed_baseline = torch.max(torch.exp(self.maintained_parameters.Ellipsoid_features[densify_point_id, 4:7]), dim = 1).values

        over_reconstructed_baseline[torch.isnan(over_reconstructed_baseline)] = 0

        over_reconstructed_mask = ( over_reconstructed_baseline > self.config.under_reconstructed_threshold)


        densify_size_reduction_factor[over_reconstructed_mask] = self.config.gaussian_split_factor_phi
        densify_size_reduction_factor = densify_size_reduction_factor.unsqueeze(-1)


        self.writer.add_scalar(
                "Adaptive/over_reconstructed_norm", over_reconstructed_mask.sum().item(), self.iteration_counter)

        self.densify_point_info = GaussianPointAdaptiveController.GaussianPointAdaptiveControllerDensifyPointInfo(
            will_be_remove_id=will_be_remove_id,
            densify_point_id=densify_point_id,
            densify_point_position_before_optimization=densify_point_position_before_optimization,
            densify_size_reduction_factor=densify_size_reduction_factor,
            densify_point_grad_position=densify_point_grad_position,
        )

    def _add_points_to_plt_figure(self, ax: plt.Axes, uv: torch.Tensor, color: str, description: str, zorder: int = 1):
        col = uv[:, 0].cpu().numpy()
        row = uv[:, 1].cpu().numpy()
        ax.scatter(col, row, s=1, c=color, label=description, zorder=zorder)

    def _add_densify_points(self):
        assert self.densify_point_info is not None
        total_valid_points_before_densify = self.maintained_parameters.point_invalid_mask.shape[0] - \
            self.maintained_parameters.point_invalid_mask.sum()
        
        pruning_point = self.densify_point_info.will_be_remove_id.shape[0]
        self.maintained_parameters.point_invalid_mask[self.densify_point_info.will_be_remove_id] = 1

        num_of_densify_points = self.densify_point_info.densify_point_id.shape[0]

        invalid_point_id_to_fill = torch.where(self.maintained_parameters.point_invalid_mask == 1)[0][:num_of_densify_points]


        # for position, we use the position before optimization for new points, so that original points and new points have different positions
        num_fillable_densify_points = 0
        if num_of_densify_points > 0:
            # num_fillable_over_reconstructed_points = over_reconstructed_point_id_to_fill.shape[0]
            num_fillable_densify_points = min(num_of_densify_points, invalid_point_id_to_fill.shape[0])
            self.maintained_parameters.Ellipsoid_position[invalid_point_id_to_fill] = \
                self.densify_point_info.densify_point_position_before_optimization[:num_fillable_densify_points]
            
            self.maintained_parameters.Ellipsoid_features[invalid_point_id_to_fill] = self.maintained_parameters.Ellipsoid_features[self.densify_point_info.densify_point_id[:num_fillable_densify_points]]
            self.maintained_parameters.Ellipsoid_features[invalid_point_id_to_fill, 4:7] -= \
                self.densify_point_info.densify_size_reduction_factor[:num_fillable_densify_points]

            densify_point_id = self.densify_point_info.densify_point_id[:num_fillable_densify_points]

            over_reconstructed_mask = (self.densify_point_info.densify_size_reduction_factor[:num_fillable_densify_points] > 1e-6).reshape(-1)
            under_reconstructed_mask = ~over_reconstructed_mask
            num_over_reconstructed = over_reconstructed_mask.sum().item()
            num_under_reconstructed = num_fillable_densify_points - num_over_reconstructed
            ##print(f"num_over_reconstructed: {num_over_reconstructed}, num_under_reconstructed: {num_under_reconstructed}")
            self.maintained_parameters.Ellipsoid_features[densify_point_id, 4:7] -= \
                    self.densify_point_info.densify_size_reduction_factor[:num_fillable_densify_points]

            if self.config.enable_sample_from_point:
                over_reconstructed_point_id = densify_point_id[over_reconstructed_mask]
                over_reconstructed_point_id_to_fill = invalid_point_id_to_fill[over_reconstructed_mask]
                assert over_reconstructed_point_id.shape[0] == over_reconstructed_point_id_to_fill.shape[0]
                point_position = self._sample_from_point(
                    point_to_split=self.maintained_parameters.Ellipsoid_position[over_reconstructed_point_id],
                    point_feature_to_split=self.maintained_parameters.Ellipsoid_features[over_reconstructed_point_id])
                self.maintained_parameters.Ellipsoid_position[over_reconstructed_point_id_to_fill] = point_position

                # rerun same function to also sample position for original points
                point_position = self._sample_from_point(
                    point_to_split=self.maintained_parameters.Ellipsoid_position[over_reconstructed_point_id],
                    point_feature_to_split=self.maintained_parameters.Ellipsoid_features[over_reconstructed_point_id])
                self.maintained_parameters.Ellipsoid_position[over_reconstructed_point_id] = point_position

                under_reconstructed_point_id = densify_point_id[under_reconstructed_mask]
                under_reconstructed_point_id_to_fill = invalid_point_id_to_fill[under_reconstructed_mask]
                under_reconstructed_point_grad_position = self.densify_point_info.densify_point_grad_position[:num_fillable_densify_points][under_reconstructed_mask]
                ##print(f"\nunder_reconstructed_grad_position_checkpoint: {under_reconstructed_point_grad_position}\n")

                self.maintained_parameters.Ellipsoid_position[under_reconstructed_point_id_to_fill] += under_reconstructed_point_grad_position * \
                    self.config.under_reconstructed_move_factor
                
                over_reconstruct_pos = self.maintained_parameters.Ellipsoid_position[over_reconstructed_point_id] - self.maintained_parameters.Ellipsoid_position[over_reconstructed_point_id_to_fill]

                if over_reconstruct_pos.numel() > 0:
                    self.writer.add_scalar(
                        "Adaptive/over_cons_moving_norm", torch.max(over_reconstruct_pos).item(), self.iteration_counter)
                
                under_reconstruct_pos = under_reconstructed_point_grad_position * self.config.under_reconstructed_move_factor
                
                if under_reconstruct_pos.numel() > 0:
                    self.writer.add_scalar(
                        "Adaptive/under_cons_moving_norm", torch.max(under_reconstruct_pos).item(), self.iteration_counter)


            
            self.maintained_parameters.point_invalid_mask[invalid_point_id_to_fill] = 0

                
        total_valid_points_after_densify = self.maintained_parameters.point_invalid_mask.shape[0] - self.maintained_parameters.point_invalid_mask.sum()
        assert total_valid_points_after_densify == total_valid_points_before_densify - pruning_point + num_fillable_densify_points

        self._log(f"\n{'='*80}")
        self._log(f"Iter {self.iteration_counter} | DENSIFICATION COMPLETED")
        self._log(f"{'='*80}")
        self._log(f"Point Cloud Changes:")
        self._log(f"  Before: {total_valid_points_before_densify} valid points")
        self._log(f"  Pruned: {pruning_point} points (transparent/too_big)")
        self._log(f"  Added: {num_fillable_densify_points} points")
        self._log(f"  After: {total_valid_points_after_densify} valid points")
        self._log(f"  Net Change: {total_valid_points_after_densify - total_valid_points_before_densify:+d} points")
        if num_fillable_densify_points > 0:
            self._log(f"\nDensification Breakdown:")
            self._log(f"  🔴 Over-reconstructed (split): {num_over_reconstructed} points")
            self._log(f"  🟢 Under-reconstructed (clone): {num_under_reconstructed} points")
        self._log(f"{'='*80}\n")
        
        self.densify_point_info = None # clear densify point info

    def reset_alpha(self):
        Ellipsoid_features = self.maintained_parameters.Ellipsoid_features
        Ellipsoid_features[:, 7] = self.config.reset_alpha_value

    def _sample_from_point(self,
                            point_to_split: torch.Tensor, # (N, 3)
                            point_feature_to_split: torch.Tensor, # (N, 56)
    ):
        select_points = point_to_split.contiguous()
        select_point_features = point_feature_to_split.contiguous()
        point_sampled = torch.zeros_like(select_points,device='cuda')
        sample_from_point(
            Ellipsoid_position=select_points,
            Ellipsoid_features=select_point_features,
            sample_result=point_sampled)
        return point_sampled  
    
    def clear_SH_info(self, Ellipsoid_features):
            Ellipsoid_features[:, 9] = 1.0
            Ellipsoid_features[:, 10:145] = 0.0

            Ellipsoid_features[:, 145] = 1.0
            Ellipsoid_features[:, 146:280] = 0.0
            
