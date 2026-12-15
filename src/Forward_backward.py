import taichi as ti
import torch
import taichi.math as tm
from dataclasses import dataclass
from utils_taichi import  Distance3D, Scale_matrix_from_scale_feature,rotation_matrix_from_quaternion,\
                          get_point_conic_and_rescale,Projection_2D,Sigmoid,softplus,get_point_probability_density_from_conic_and_rescale,\
                          Signal2Spectrum, steering_vector_UPA, grad_SV_angle,grad_exp_from_conic_and_rescale,get_steering_vector_conj,\
                          project_Rotation_jacobian,project_covariance_jacobian,norm_gradient_normal
                        
from utils_taichi import get_rotation_matrix
from Func_SH_taichi import*
from dataclass_wizard import YAMLWizard
import time 
import gc
import pandas as pd
import os
from typing import List, Tuple, Optional, Callable

c=299792458.0
vec136f = ti.types.vector(136, ti.f32)
mat25x2f = ti.types.matrix(n=25, m=2, dtype=ti.f32)
mat25x3f = ti.types.matrix(n=25, m=3, dtype=ti.f32)
vec25f = ti.types.vector(25, ti.f32)
mat136x3f = ti.types.matrix(136, 3, ti.f32)
mat16x2f = ti.types.matrix(n=16, m=2, dtype=ti.f32)
mat16x3f = ti.types.matrix(n=16, m=3, dtype=ti.f32)
vec16f = ti.types.vector(16, ti.f32)

@ti.kernel
def filter_out_the_invalid_point(
                    phi: ti.types.ndarray(ti.f32, ndim=2), #N*1
                    point_in_range_mask: ti.types.ndarray(ti.i8, ndim=1),
                    ):
    for idx in range(phi.shape[0]):
        if phi[idx,0] > 0.5 * tm.pi or phi[idx,0]< -0.5 * tm.pi:
            point_in_range_mask[idx] = ti.cast(0, ti.i8)
        else:
            point_in_range_mask[idx] = ti.cast(1, ti.i8)

@ti.kernel
def fill_up_normal_vector_Rx(
                            normal_vector_Rx: ti.types.ndarray(ti.f32, ndim=2), #N*3
                            elevation_grid: ti.types.ndarray(ti.f32, ndim=1), #N
                            azimuth_grid: ti.types.ndarray(ti.f32, ndim=1), #N
                            ):
    for idx in ti.ndrange(normal_vector_Rx.shape[0]):
        elevation = elevation_grid[idx]
        azimuth = azimuth_grid[idx]

        normal_vector_Rx[idx, 0] = tm.sin(elevation) * tm.cos(azimuth)
        normal_vector_Rx[idx, 1] = tm.sin(elevation) * tm.sin(azimuth)
        normal_vector_Rx[idx, 2] = tm.cos(elevation)

    
def get_normal_vector_Rx(nums_pixels):

    azimuth = torch.linspace(-89.0, 90.0, 180, device='cuda') / 180.0 * torch.pi
    elevation = torch.linspace(1.0, 180.0, 180, device='cuda') / 180.0 * torch.pi

    elevation_grid, azimuth_grid = torch.meshgrid(elevation, azimuth, indexing="ij")
    elevation_grid = elevation_grid.reshape(-1)
    azimuth_grid = azimuth_grid.reshape(-1)

    normal_vector_Rx = torch.zeros((nums_pixels, 3), device='cuda')

    fill_up_normal_vector_Rx(
        normal_vector_Rx=normal_vector_Rx,
        elevation_grid=elevation_grid,
        azimuth_grid=azimuth_grid
    )

    return normal_vector_Rx

@ti.kernel 
def Valid_Ellipsoid_count(  
                            point_id_in_range: ti.types.ndarray(ti.i32, ndim=1),  # (N,)      
                            filtered_point_id_in_range_phi: ti.types.ndarray(ti.i32, ndim=1),#(M,)
                            Tx_position:ti.types.ndarray(ti.f32, ndim=1), #3
                            Rx_position:ti.types.ndarray(ti.f32, ndim=1), #3
                            Ellipsoid_position: ti.types.ndarray(ti.f32, ndim=2), #N*3
                            Ellipsoid_features: ti.types.ndarray(ti.f32, ndim=2),  #feature （N,282）
                            num_key_Tx: ti.types.ndarray(ti.i32, ndim=1),  #(N,)
                            num_key_Rx: ti.types.ndarray(ti.i32, ndim=1),  #(N,)
                            filtered_normal_vector_Tx: ti.types.ndarray(ti.f32, ndim=2),#N*3
                            normal_vector_pixels: ti.types.ndarray(ti.f32, ndim=2),#(nums_pixels,3)
                            total_count:ti.types.ndarray(ti.i64, ndim=1),  #(2.)
                            ): 
    eps = 1e-6

    #0 Initialization
    total_num_of_target_Ellipsoids = filtered_point_id_in_range_phi.shape[0] #num_elements
    total_num_of_related_Ellipsoids = point_id_in_range.shape[0]
    num_of_pixels = normal_vector_pixels.shape[0]

    #Tx side first
    for target_idx in ti.ndrange(total_num_of_target_Ellipsoids):
        
        target_index = filtered_point_id_in_range_phi[target_idx]

        nv_Tx = tm.vec3(filtered_normal_vector_Tx[target_idx,0], filtered_normal_vector_Tx[target_idx,1], filtered_normal_vector_Tx[target_idx,2])
        Ant_Tx = tm.vec3(Tx_position[0],Tx_position[1],Tx_position[2])

        # Target Ellipsoid's Distance
        xyz_3D = tm.vec3(Ellipsoid_position[target_index,0], 
                         Ellipsoid_position[target_index,1], Ellipsoid_position[target_index,2])

        Target_Distance_Tx = Distance3D(xyz_3D, Ant_Tx, nv_Tx)

        for related_idx in ti.ndrange( total_num_of_related_Ellipsoids):
    
            related_index = point_id_in_range[related_idx]

            if related_index == target_index:
                num_key_Tx[target_idx] += 1
                continue

            mask_distance_Tx = ti.int8(0)
            mask_projection_Tx = ti.int8(0)
            ######
            #From distance's perspective, filtering
            xyz_3D_related = tm.vec3(Ellipsoid_position[related_index,0], 
                                Ellipsoid_position[related_index,1], Ellipsoid_position[related_index,2])
            Temp_Tx = Distance3D(xyz_3D_related, Ant_Tx, nv_Tx)

            if Temp_Tx > 0 and ( ti.abs(Temp_Tx - Target_Distance_Tx) <=eps or Temp_Tx < Target_Distance_Tx):

                mask_distance_Tx = ti.int8(1)
            
            if mask_distance_Tx == 0:
                continue

            ######

            ######
            #From Projection perspective, filtering

            #1 Tx_side_projection

            #1.1 From features get Cov_matrices of all relevant Ellipsoids.
            q_Tx = tm.vec4([Ellipsoid_features[related_index, offset] for offset in ti.static(range(4))])
            q_Tx = q_Tx/q_Tx.norm()  # Activation of quaternion
            s_Tx = tm.vec3([Ellipsoid_features[related_index, offset] for offset in ti.static(range(4,7))])
            s_Tx = tm.exp(s_Tx)     # Activation of scale
            R_Tx = rotation_matrix_from_quaternion(q_Tx) # Rotation matrix of Cov
            S_Tx = Scale_matrix_from_scale_feature(s_Tx) # Scale matrix of Cov
            Cov_3D_Tx = R_Tx @ S_Tx @ S_Tx.transpose() @ R_Tx.transpose() # Cov matrix of 3D

            #1.2 Rotate and projection, get 2D positions and features
            xy_2D_Tx, Cov_2D_Tx,_ = Projection_2D(xyz_3D_related, Cov_3D_Tx, Ant_Tx, nv_Tx) # Projection to 2D

            #1.3 Get the radius of the 2D Ellipsoids
            lamdbda_Tx = (Cov_2D_Tx[0, 0] + Cov_2D_Tx[1, 1] +
                            ti.sqrt((Cov_2D_Tx[0, 0] - Cov_2D_Tx[1, 1]) * (Cov_2D_Tx[0, 0] - Cov_2D_Tx[1, 1]) + 4.0 * Cov_2D_Tx[0, 1] * Cov_2D_Tx[1, 0])) / 2.0
            radius2D_Tx = 3.0 * ti.sqrt(lamdbda_Tx)

            #1.4 Filtering according to the radius
            if ti.abs(xy_2D_Tx[0]) < radius2D_Tx and ti.abs(xy_2D_Tx[1]) < radius2D_Tx:
                mask_projection_Tx = ti.int8(1)

            ######

            if mask_distance_Tx == 1 and mask_projection_Tx == 1:
                num_key_Tx[target_idx] += 1
    
    for target_idx in ti.ndrange(total_num_of_target_Ellipsoids):

        target_index = filtered_point_id_in_range_phi[target_idx]

        # Target Ellipsoid's Distance
        xyz_3D = tm.vec3(Ellipsoid_position[target_index,0], 
                        Ellipsoid_position[target_index,1], Ellipsoid_position[target_index,2])

        #2.1 From features get Cov_matrices of all relevant Ellipsoids.
        q_Rx = tm.vec4([Ellipsoid_features[target_index, offset] for offset in ti.static(range(4))])
        q_Rx = q_Rx/q_Rx.norm()  # Activation of quaternion
        s_Rx = tm.vec3([Ellipsoid_features[target_index, offset] for offset in ti.static(range(4,7))])
        s_Rx = tm.exp(s_Rx)     # Activation of scale

        for pixel_idx in ti.ndrange(num_of_pixels):

            nv_Rx = tm.vec3(normal_vector_pixels[pixel_idx,0], normal_vector_pixels[pixel_idx,1], normal_vector_pixels[pixel_idx,2])

            Ant_Rx = tm.vec3(Rx_position[0],Rx_position[1],Rx_position[2])

            mask_distance_Rx = ti.int8(0)
            mask_projection_Rx = ti.int8(0)
            ######
            #From distance's perspective, filtering
            Target_Distance_Rx = Distance3D(xyz_3D, Ant_Rx, nv_Rx)

            if Target_Distance_Rx > 0 :

                mask_distance_Rx = ti.int8(1)

            ######

            if mask_distance_Rx == 0:
                continue

            ######
            #From Projection perspective, filtering

            #2 Rx_side_projection

            R_Rx = rotation_matrix_from_quaternion(q_Rx) # Rotation matrix of Cov
            S_Rx = Scale_matrix_from_scale_feature(s_Rx) # Scale matrix of Cov
            Cov_3D_Rx = R_Rx @ S_Rx @ S_Rx.transpose() @ R_Rx.transpose() # Cov matrix of 3D

            #2.2 Rotate and projection, get 2D positions and features
            xy_2D_Rx, Cov_2D_Rx,_ = Projection_2D(xyz_3D, Cov_3D_Rx, Ant_Rx, nv_Rx) # Projection to 2D


            #2.3 Get the radius of the 2D Ellipsoids
            lamdbda_Rx = (Cov_2D_Rx[0, 0] + Cov_2D_Rx[1, 1] +
                            ti.sqrt((Cov_2D_Rx[0, 0] - Cov_2D_Rx[1, 1]) * (Cov_2D_Rx[0, 0] - Cov_2D_Rx[1, 1]) + 4.0 * Cov_2D_Rx[0, 1] * Cov_2D_Rx[1, 0])) / 2.0
            radius2D_Rx = 3.0 * ti.sqrt(lamdbda_Rx)

            #2.4 Filtering according to the radius
            if ti.abs(xy_2D_Rx[0]) < radius2D_Rx and ti.abs(xy_2D_Rx[1]) < radius2D_Rx:
                mask_projection_Rx = ti.int8(1)

            ######
            if mask_distance_Rx == 1 and mask_projection_Rx == 1:
                num_key_Rx[pixel_idx] += 1

    for target_idx in ti.ndrange(total_num_of_target_Ellipsoids):

        if num_key_Tx[target_idx] > 0:
            total_count[0] += num_key_Tx[target_idx]

    for pixel_idx in ti.ndrange(num_of_pixels):
        if num_key_Rx[pixel_idx] > 0:
            total_count[1] += num_key_Rx[pixel_idx]

@ti.kernel 
def Get_keys(   
                Encoded_key_Tx: ti.types.ndarray(ti.i64, ndim=1),  #(M,1)
                Encoded_key_Rx: ti.types.ndarray(ti.i64, ndim=1),  #(M,1)
                point_id_in_range: ti.types.ndarray(ti.i32, ndim=1),  # (N,)      
                filtered_point_id_in_range_phi: ti.types.ndarray(ti.i32, ndim=1),#(M,)
                Tx_position:ti.types.ndarray(ti.f32, ndim=1), #3
                Rx_position:ti.types.ndarray(ti.f32, ndim=1), #3
                Ellipsoid_position: ti.types.ndarray(ti.f32, ndim=2), #N*3
                Ellipsoid_features: ti.types.ndarray(ti.f32, ndim=2),
                num_key_Tx: ti.types.ndarray(ti.i32, ndim=1),  #(N,)
                num_key_Rx: ti.types.ndarray(ti.i32, ndim=1),  #(N,)
                filtered_normal_vector_Tx: ti.types.ndarray(ti.f32, ndim=2),#N*3
                normal_vector_pixels: ti.types.ndarray(ti.f32, ndim=2),#(nums_pixels,3)
                depth_to_sort_key_scale:ti.f32,
                wavelength:ti.f32,
                ): 
    eps =1e-6
    
    total_num_of_target_Ellipsoids = filtered_point_id_in_range_phi.shape[0] #num_elements
    total_num_of_related_Ellipsoids = point_id_in_range.shape[0]
    num_of_pixels = normal_vector_pixels.shape[0]

    #Tx_side first
    for target_idx in ti.ndrange(total_num_of_target_Ellipsoids):
        
        target_index = filtered_point_id_in_range_phi[target_idx]

        nv_Tx = tm.vec3(filtered_normal_vector_Tx[target_idx,0], filtered_normal_vector_Tx[target_idx,1], filtered_normal_vector_Tx[target_idx,2])
        Ant_Tx = tm.vec3(Tx_position[0],Tx_position[1],Tx_position[2])

        # Target Ellipsoid's Distance
        xyz_3D = tm.vec3(Ellipsoid_position[target_index,0], 
                         Ellipsoid_position[target_index,1], Ellipsoid_position[target_index,2])

        Target_Distance_Tx = Distance3D(xyz_3D, Ant_Tx, nv_Tx)
        
        count_Tx=0
        start_idx_Tx = 0
        
        for i in ti.ndrange(target_idx):
            start_idx_Tx += num_key_Tx[i]

        for related_idx in ti.ndrange(total_num_of_related_Ellipsoids):

            related_index = point_id_in_range[related_idx]

            xyz_3D_related = tm.vec3(Ellipsoid_position[related_index,0], Ellipsoid_position[related_index,1], Ellipsoid_position[related_index,2])
            Temp_Tx = Distance3D(xyz_3D_related, Ant_Tx, nv_Tx)

            

            if related_index == target_index:

                Temp_Tx = ti.max(Temp_Tx, wavelength)
                Encoded_target_idx_Tx = ti.cast(target_idx,ti.i32)
                Encoded_related_idx_Tx = ti.cast(related_idx,ti.i32)
                Encoded_Distance_Tx = ti.cast(Temp_Tx * depth_to_sort_key_scale,ti.i32)


                sort_key_Tx = (ti.cast(Encoded_target_idx_Tx, ti.i64) << 40) + (ti.cast(Encoded_Distance_Tx, ti.i64) << 24) + (ti.cast(Encoded_related_idx_Tx, ti.i64) )

                Encoded_key_Tx[start_idx_Tx + count_Tx] = sort_key_Tx

                count_Tx += 1

                continue

            mask_distance_Tx = ti.int8(0)
            mask_projection_Tx = ti.int8(0)


            if Temp_Tx > 0 and (ti.abs(Temp_Tx - Target_Distance_Tx) <= eps or Temp_Tx < Target_Distance_Tx):

                mask_distance_Tx = ti.int8(1)
            
            if mask_distance_Tx == 0:
                continue

            # Avoid too small distance:
            Temp_Tx = ti.max(Temp_Tx, wavelength)


            #1 Tx_side_projection

            #1.1 From features get Cov_matrices of all relevant Ellipsoids.
            q_Tx = tm.vec4([Ellipsoid_features[related_index, offset] for offset in ti.static(range(4))])
            q_Tx = q_Tx/q_Tx.norm()  # Activation of quaternion
            s_Tx = tm.vec3([Ellipsoid_features[related_index, offset] for offset in ti.static(range(4,7))])
            s_Tx = tm.exp(s_Tx)     # Activation of scale
            R_Tx = rotation_matrix_from_quaternion(q_Tx) # Rotation matrix of Cov
            S_Tx = Scale_matrix_from_scale_feature(s_Tx) # Scale matrix of Cov
            Cov_3D_Tx = R_Tx @ S_Tx @ S_Tx.transpose() @ R_Tx.transpose() # Cov matrix of 3D

            #1.2 Rotate and projection, get 2D positions and features
            xy_2D_Tx, Cov_2D_Tx,_ = Projection_2D(xyz_3D_related, Cov_3D_Tx, Ant_Tx, nv_Tx) # Projection to 2D    

            #1.3 Get the radius of the 2D Ellipsoids
            lamdbda_Tx = (Cov_2D_Tx[0, 0] + Cov_2D_Tx[1, 1] +
                            ti.sqrt((Cov_2D_Tx[0, 0] - Cov_2D_Tx[1, 1]) * (Cov_2D_Tx[0, 0] - Cov_2D_Tx[1, 1]) + 4.0 * Cov_2D_Tx[0, 1] * Cov_2D_Tx[1, 0])) / 2.0
            radius2D_Tx = 3.0 * ti.sqrt(lamdbda_Tx)

            #1.4 Filtering according to the radius
            if ti.abs(xy_2D_Tx[0]) < radius2D_Tx and ti.abs(xy_2D_Tx[1]) < radius2D_Tx:
                mask_projection_Tx = ti.int8(1)

            ######

            if mask_distance_Tx == 1 and mask_projection_Tx == 1:

                Encoded_target_idx_Tx = ti.cast(target_idx,ti.i32)
                Encoded_related_idx_Tx = ti.cast(related_idx,ti.i32)
                Encoded_Distance_Tx = ti.cast(Temp_Tx * depth_to_sort_key_scale,ti.i32)


                sort_key_Tx = (ti.cast(Encoded_target_idx_Tx, ti.i64) << 40) + (ti.cast(Encoded_Distance_Tx, ti.i64) << 24) + (ti.cast(Encoded_related_idx_Tx, ti.i64) )

                Encoded_key_Tx[start_idx_Tx + count_Tx] = sort_key_Tx

                count_Tx += 1

            
    #Rx side 

    for pixel_idx in ti.ndrange(num_of_pixels):

        nv_Rx = tm.vec3(normal_vector_pixels[pixel_idx,0], normal_vector_pixels[pixel_idx,1], normal_vector_pixels[pixel_idx,2])

        Ant_Rx = tm.vec3(Rx_position[0],Rx_position[1],Rx_position[2])

        count_Rx=0

        start_idx_Rx = 0
        
        for i in ti.ndrange(pixel_idx):
            start_idx_Rx += num_key_Rx[i]


        for target_idx in ti.ndrange( total_num_of_target_Ellipsoids):
    
            target_index = filtered_point_id_in_range_phi[target_idx]

            # Target Ellipsoid's Distance
            xyz_3D = tm.vec3(Ellipsoid_position[target_index,0], Ellipsoid_position[target_index,1], Ellipsoid_position[target_index,2])

            mask_distance_Rx = ti.int8(0)
            mask_projection_Rx = ti.int8(0)
            ######
            #From distance's perspective, filtering
            Target_Distance_Rx = Distance3D(xyz_3D, Ant_Rx, nv_Rx)

            if Target_Distance_Rx > 0 :

                #num_key_Tx[target_index] += 1
                mask_distance_Rx = ti.int8(1)

            ######

            if mask_distance_Rx == 0:
                continue
                
            # Avoid too small distance:
            Target_Distance_Rx = ti.max(Target_Distance_Rx, wavelength)


            ######
            #From Projection perspective, filtering

            #2 Rx_side_projection

            #2.1 From features get Cov_matrices of all relevant Ellipsoids.
            q_Rx = tm.vec4([Ellipsoid_features[target_index, offset] for offset in ti.static(range(4))])
            q_Rx = q_Rx/q_Rx.norm()  # Activation of quaternion
            s_Rx = tm.vec3([Ellipsoid_features[target_index, offset] for offset in ti.static(range(4,7))])
            s_Rx = tm.exp(s_Rx)     # Activation of scale
            R_Rx = rotation_matrix_from_quaternion(q_Rx) # Rotation matrix of Cov
            S_Rx = Scale_matrix_from_scale_feature(s_Rx) # Scale matrix of Cov
            Cov_3D_Rx = R_Rx @ S_Rx @ S_Rx.transpose() @ R_Rx.transpose() # Cov matrix of 3D

            #2.2 Rotate and projection, get 2D positions and features
            xy_2D_Rx, Cov_2D_Rx,_ = Projection_2D(xyz_3D, Cov_3D_Rx, Ant_Rx, nv_Rx) # Projection to 2D


            #2.3 Get the radius of the 2D Ellipsoids
            lamdbda_Rx = (Cov_2D_Rx[0, 0] + Cov_2D_Rx[1, 1] +
                            ti.sqrt((Cov_2D_Rx[0, 0] - Cov_2D_Rx[1, 1]) * (Cov_2D_Rx[0, 0] - Cov_2D_Rx[1, 1]) + 4.0 * Cov_2D_Rx[0, 1] * Cov_2D_Rx[1, 0])) / 2.0
            radius2D_Rx = 3.0 * ti.sqrt(lamdbda_Rx)

            #2.4 Filtering according to the radius
            if ti.abs(xy_2D_Rx[0]) < radius2D_Rx and ti.abs(xy_2D_Rx[1]) < radius2D_Rx:
                mask_projection_Rx = ti.int8(1)

            ######
            if mask_distance_Rx == 1 and mask_projection_Rx == 1:

                Encoded_pixel_idx_Rx = ti.cast( pixel_idx, ti.i64)
                Encoded_target_idx_Rx = ti.cast( target_idx, ti.i64)
                Encoded_Distance_Rx = ti.cast( Target_Distance_Rx * depth_to_sort_key_scale, ti.i64)

                # 24bit pixels_num + 16bit distance + 24bit target_idx
                sort_key_Rx = (ti.cast(Encoded_pixel_idx_Rx, ti.i64) << 40) + (ti.cast(Encoded_Distance_Rx, ti.i64) << 24) + (ti.cast(Encoded_target_idx_Rx, ti.i64) )

                Encoded_key_Rx[start_idx_Rx + count_Rx] = sort_key_Rx

                count_Rx += 1


@ti.kernel
def find_related_start_end_end_idx( Encoded_key_Tx: ti.types.ndarray(ti.i64, ndim=1),  
                                    Encoded_key_Rx: ti.types.ndarray(ti.i64, ndim=1),  
                                    start_end_idx_Tx: ti.types.ndarray(ti.i32, ndim=2), #(M,2)
                                    start_end_idx_Rx: ti.types.ndarray(ti.i32, ndim=2), #(pixels,2)
                                    ):
    #Tx side
    for i in ti.ndrange(Encoded_key_Tx.shape[0] - 1):
        sort_key_Tx = Encoded_key_Tx[i]
        target_idx_Tx = ti.cast(sort_key_Tx >> 40, ti.i32)
        next_sort_key_Tx = Encoded_key_Tx[i+1]
        next_target_idx_Tx = ti.cast(next_sort_key_Tx >> 40, ti.i32)

        if target_idx_Tx != next_target_idx_Tx:
            
            # [...,0] means starting index; while [...,1] means ending index
            start_end_idx_Tx[next_target_idx_Tx, 0] = i + 1 

            start_end_idx_Tx[target_idx_Tx, 1] = i + 1 

    last_sort_key_Tx = Encoded_key_Tx[Encoded_key_Tx.shape[0] - 1]

    last_target_idx_Tx = ti.cast(last_sort_key_Tx >> 40, ti.i32)

    start_end_idx_Tx[last_target_idx_Tx, 1] = Encoded_key_Tx.shape[0]

    #Rx side
    for i in ti.ndrange(Encoded_key_Rx.shape[0] - 1):
        sort_key_Rx = Encoded_key_Rx[i]
        pixel_idx_Rx = ti.cast(sort_key_Rx >> 40, ti.i32)
        next_sort_key_Rx = Encoded_key_Rx[i+1]
        next_pixel_idx_Rx = ti.cast(next_sort_key_Rx >> 40, ti.i32)

        if pixel_idx_Rx != next_pixel_idx_Rx:
            start_end_idx_Rx[next_pixel_idx_Rx, 0] = i + 1 
            start_end_idx_Rx[pixel_idx_Rx, 1] = i + 1

    last_sort_key_Rx = Encoded_key_Rx[Encoded_key_Rx.shape[0] - 1]

    last_pixel_idx_Rx = ti.cast(last_sort_key_Rx >> 40, ti.i32)

    start_end_idx_Rx[last_pixel_idx_Rx, 1] = Encoded_key_Rx.shape[0]

@ti.kernel 
def Wireless_Rendering_Tx(  
                        point_id_in_range: ti.types.ndarray(ti.i32, ndim=1),  # (N,)      
                        filtered_point_id_in_range_phi: ti.types.ndarray(ti.i32, ndim=1),#(M,1)
                        Tx_position:ti.types.ndarray(ti.f32, ndim=1), #3
                        Ellipsoid_position: ti.types.ndarray(ti.f32, ndim=2), #N*3
                        Ellipsoid_features: ti.types.ndarray(ti.f32, ndim=2),
                        filtered_normal_vector_Tx: ti.types.ndarray(ti.f32, ndim=2),#N*3
                        SBH_input: ti.types.ndarray(ti.f32, ndim=2), #N*2
                        wavelength:ti.f32,
                        ): 
    eps = 1e-6
    eps1 = 1e-10

    total_num_of_target_Ellipsoids_Tx = filtered_point_id_in_range_phi.shape[0] #num_elements

    total_num_of_target_Ellipsoids = point_id_in_range.shape[0]

    
    for target_idx in ti.ndrange(total_num_of_target_Ellipsoids_Tx):
        
        target_index = filtered_point_id_in_range_phi[target_idx]

        nv_Tx = tm.vec3(filtered_normal_vector_Tx[target_idx,0], filtered_normal_vector_Tx[target_idx,1], filtered_normal_vector_Tx[target_idx,2])

        Ant_Tx = tm.vec3(Tx_position[0],Tx_position[1],Tx_position[2])


        #1 Get Target Ellipsoid's Distance
        xyz_3D = tm.vec3(Ellipsoid_position[target_index,0], 
                         Ellipsoid_position[target_index,1], Ellipsoid_position[target_index,2])

        Target_Distance_Tx = Distance3D(xyz_3D, Ant_Tx, nv_Tx)

        #3 Initialize the temp_phase and temp_amplitude, to calculate the SBH_input
        temp_phase = 0.0
        temp_amp = 1.0

        # To save the minimum distance for Free Space Loss
        min_distance_Tx = Target_Distance_Tx 

        #4 Find the satisfied related Ellipsoids and rendering
        for related_idx in ti.ndrange(total_num_of_target_Ellipsoids):

            #From Distance perspective, filtering
            #####
            #4.1 Initialize the mask
            mask_distance_Tx = ti.int8(0)
            mask_projection_Tx = ti.int8(0)
            
            related_index = point_id_in_range[related_idx]

            if related_index == target_index:
                continue

            #4.2 From distance's perspective, filtering
            xyz_3D_related = tm.vec3(Ellipsoid_position[related_index,0], 
                                Ellipsoid_position[related_index,1], Ellipsoid_position[related_index,2])
            Related_Distance_Tx = Distance3D(xyz_3D_related, Ant_Tx, nv_Tx)

            if Related_Distance_Tx > 0 and ( ti.abs(Related_Distance_Tx - Target_Distance_Tx) <=eps or Related_Distance_Tx < Target_Distance_Tx): 

                mask_distance_Tx = ti.int8(1)

            if mask_distance_Tx == 0:
                continue

            ######

            #4.3 Tx_side_projection

            #4.3.1 From features get Cov_matrices of all relevant Ellipsoids.
            q_Tx = tm.vec4([Ellipsoid_features[related_index, offset] for offset in ti.static(range(4))])
            q_Tx = q_Tx/q_Tx.norm()  # Activation of quaternion
            s_Tx = tm.vec3([Ellipsoid_features[related_index, offset] for offset in ti.static(range(4,7))])
            s_Tx = tm.exp(s_Tx)     # Activation of scale
            R_Tx = rotation_matrix_from_quaternion(q_Tx) # Rotation matrix of Cov
            S_Tx = Scale_matrix_from_scale_feature(s_Tx) # Scale matrix of Cov
            Cov_3D_Tx = R_Tx @ S_Tx @ S_Tx.transpose() @ R_Tx.transpose() # Cov matrix of 3D

            #4.3.2 Rotate and projection, get 2D positions and features
            xy_2D_Tx, Cov_2D_Tx,_ = Projection_2D(xyz_3D_related, Cov_3D_Tx, Ant_Tx, nv_Tx) # Projection to 2D

            #4.3.3 Get the radius of the 2D Ellipsoids
            lamdbda_Tx = (Cov_2D_Tx[0, 0] + Cov_2D_Tx[1, 1] +
                            ti.sqrt((Cov_2D_Tx[0, 0] - Cov_2D_Tx[1, 1]) * (Cov_2D_Tx[0, 0] - Cov_2D_Tx[1, 1]) + 4.0 * Cov_2D_Tx[0, 1] * Cov_2D_Tx[1, 0])) / 2.0
            radius2D_Tx = 3.0 * ti.sqrt(lamdbda_Tx)

            #4.3.4 Filtering according to the radius              
            if ti.abs(xy_2D_Tx[0]) < radius2D_Tx and ti.abs(xy_2D_Tx[1]) < radius2D_Tx:
                mask_projection_Tx = ti.int8(1)

            if mask_distance_Tx == 1 and mask_projection_Tx == 1: # 
                
                #5.1.1 Get properties of related_Ellipsoid
                conic_and_rescale_Tx = get_point_conic_and_rescale(Cov_2D_Tx)

                gaussian_alpha = get_point_probability_density_from_conic_and_rescale(
                        gaussian_mean = xy_2D_Tx,
                        conic_and_rescale = conic_and_rescale_Tx
                    )
                
                Alpha = Sigmoid(Ellipsoid_features[related_index, 7]) * gaussian_alpha

                Alpha = ti.min(Alpha, 0.99)
                
                gamma = Sigmoid(Ellipsoid_features[related_index,8]) * wavelength * gaussian_alpha

                #5.1.2 Update Temp_phase and Temp_amp
                temp_phase += ( -2 * tm.pi * gamma / wavelength )
                temp_amp *= (1-Alpha)

                #5.1.3 Update the min_distance_Tx
                min_distance_Tx = ti.min(min_distance_Tx, Related_Distance_Tx)
            
        #6. Free Space Loss calculation

        #6.1 Get the Free Space Loss for Tx_side
        temp_phase += (- 2 * tm.pi * min_distance_Tx / wavelength)
        temp_amp *= (wavelength / (4 * tm.pi * min_distance_Tx + eps1))

        temp_csi = tm.vec2(temp_amp * ti.cos(temp_phase), temp_amp * ti.sin(temp_phase))

        SBH_input[target_idx,0] = temp_csi[0]
        SBH_input[target_idx,1] = temp_csi[1]

@ti.kernel 
def Wireless_Rendering(
                        point_id_in_range: ti.types.ndarray(ti.i32, ndim=1),  # (N,)  
                        filtered_point_id_in_range_phi: ti.types.ndarray(ti.i32, ndim=1),  # (M,)
                        Tx_position:ti.types.ndarray(ti.f32, ndim=1), #3      
                        Rx_position:ti.types.ndarray(ti.f32, ndim=1), #3
                        Ellipsoid_position: ti.types.ndarray(ti.f32, ndim=2), #N*3
                        Ellipsoid_features: ti.types.ndarray(ti.f32, ndim=2),  #feature （N,282）
                        filtered_normal_vector_Tx:ti.types.ndarray(ti.f32, ndim=2), #(M,3)
                        filtered_normal_vector_Rx: ti.types.ndarray(ti.f32, ndim=2), # [M*3]
                        normal_vector_pixels: ti.types.ndarray(ti.f32, ndim=2), # [num_pixels*3]
                        num_related_Ellipsoids:ti.types.ndarray(ti.i32, ndim=1),  #(N,)
                        deg:ti.i32,
                        wavelength:ti.f32,
                        depth_to_sort_key_scale:ti.f32,
                        Encoded_key_Tx: ti.types.ndarray(ti.i64, ndim=1),  #(M,1)
                        Encoded_key_Rx: ti.types.ndarray(ti.i64, ndim=1),  #(pixels,1)
                        start_end_idx_Tx: ti.types.ndarray(ti.i32, ndim=2), # (M,2)
                        start_end_idx_Rx: ti.types.ndarray(ti.i32, ndim=2), # (pixels,2)
                        total_csi:ti.types.ndarray(ti.f32, ndim=2),   # (Antenna_num, 2),
                        csi_without_steering:ti.types.ndarray(ti.f32, ndim=2),  # (num_pixels,1),
                        SBH_input: ti.types.ndarray(ti.f32, ndim=2), #N*2
                        csi_backward_buffer: ti.types.ndarray(ti.f32, ndim=2), # (total_count[1], 2)
                        accumulated_CSI_for_target_Ellipsoids: ti.types.ndarray(ti.f32, ndim=3), # (M, 16, 2)
                        Rx_row: ti.i32,
                        Rx_col: ti.i32,
                        vertical_spacing: ti.f32,
                        horizontal_spacing: ti.f32,
                        ): 
    #eps = 1e-6
    eps1 = 1e-10

    total_num_of_target_Ellipsoids = filtered_point_id_in_range_phi.shape[0] 
    total_num_of_related_Ellipsoids = point_id_in_range.shape[0]
    num_of_pixels = normal_vector_pixels.shape[0]

    scatter_constant = tm.sqrt(4 * tm.pi) / wavelength
    # scatter_constant = 1.0

    #Tx side_rendering_first

    for target_idx in ti.ndrange(total_num_of_target_Ellipsoids):

        target_index = filtered_point_id_in_range_phi[target_idx]

        #6.1 get the number of related Ellipsoids
        target_start_idx = start_end_idx_Tx[target_idx, 0]
        target_end_idx = start_end_idx_Tx[target_idx, 1]
        num_related_Ellipsoids_Tx = target_end_idx - target_start_idx
        if num_related_Ellipsoids_Tx == 0:
            continue
        
        #6.2 Get the free space loss first

        target_position = tm.vec3(Ellipsoid_position[target_index,0],
                                 Ellipsoid_position[target_index,1], 
                                 Ellipsoid_position[target_index,2])
        
        Ant_Tx = tm.vec3(Tx_position[0],Tx_position[1],Tx_position[2])

        min_distance_Tx = (target_position - Ant_Tx).norm()

        temp_phase = -2 * tm.pi * min_distance_Tx / wavelength
        temp_amp = wavelength / (4 * tm.pi * min_distance_Tx + eps1) * scatter_constant

        #6.3 Tx_side_rendering
        if num_related_Ellipsoids_Tx > 1:
            for j in ti.ndrange(num_related_Ellipsoids_Tx):
                key_Tx_idx = target_start_idx + j

                related_idx = ti.cast(Encoded_key_Tx[key_Tx_idx] & ti.u64(0xFFFFFF), ti.i32)

                related_index = point_id_in_range[related_idx]

                if related_index != target_index:

                    #6.3.1 Projection

                    num_related_Ellipsoids[related_index] += 1
                    
                    nv_Tx = tm.vec3(filtered_normal_vector_Tx[target_idx,0], filtered_normal_vector_Tx[target_idx,1], filtered_normal_vector_Tx[target_idx,2])

                    xyz_3D_related = tm.vec3(Ellipsoid_position[related_index,0], Ellipsoid_position[related_index,1], Ellipsoid_position[related_index,2])

                    q_Tx = tm.vec4([Ellipsoid_features[related_index, offset] for offset in ti.static(range(4))])
                    q_Tx = q_Tx/q_Tx.norm()  # Activation of quaternion
                    s_Tx = tm.vec3([Ellipsoid_features[related_index, offset] for offset in ti.static(range(4,7))])
                    s_Tx = tm.exp(s_Tx)     # Activation of scale
                    R_Tx = rotation_matrix_from_quaternion(q_Tx) # Rotation matrix of Cov
                    S_Tx = Scale_matrix_from_scale_feature(s_Tx) # Scale matrix of Cov
                    Cov_3D_Tx = R_Tx @ S_Tx @ S_Tx.transpose() @ R_Tx.transpose() # Cov matrix of 3D

                    #6.3.2 Rotate and projection, get 2D positions and features
                    xy_2D_Tx, Cov_2D_Tx,_ = Projection_2D(xyz_3D_related, Cov_3D_Tx, Ant_Tx, nv_Tx) # Projection to 2D

                    conic_and_rescale_Tx = get_point_conic_and_rescale(Cov_2D_Tx)
                    
                    #6.3.3 Get the Alpha & gamma's value

                    gaussian_alpha = get_point_probability_density_from_conic_and_rescale(
                        gaussian_mean=xy_2D_Tx,
                        conic_and_rescale=conic_and_rescale_Tx
                    )

                    Alpha = Sigmoid(Ellipsoid_features[related_index, 7]) * gaussian_alpha

                    Alpha = ti.min(Alpha, 0.99)
                    
                    gamma = Sigmoid(Ellipsoid_features[related_index,8]) * wavelength * gaussian_alpha

                    #6.3.4 Wireless Rendering
                    temp_phase += ( -2 * tm.pi * gamma / wavelength )
                    temp_amp *= (1-Alpha)

        temp_csi = tm.vec2(temp_amp * ti.cos(temp_phase), temp_amp * ti.sin(temp_phase))

        SBH_input[target_idx,0] = temp_csi[0]
        SBH_input[target_idx,1] = temp_csi[1]

    for pixel_idx in  ti.ndrange(num_of_pixels):  #

        #6.4 Firstly, get the target_idx

        target_start_idx = start_end_idx_Rx[pixel_idx, 0]
        target_end_idx = start_end_idx_Rx[pixel_idx, 1]
        num_related_Ellipsoids_Rx = target_end_idx - target_start_idx
        if num_related_Ellipsoids_Rx == 0:
            continue

        #6.5 Get the free space loss first
        key_Rx = Encoded_key_Rx[target_end_idx - 1 ]
        min_distance_Rx_scaled = ti.cast( (key_Rx >> 24) & ti.u64(0xFFFF), ti.f32)
        min_distance_Rx = min_distance_Rx_scaled / depth_to_sort_key_scale
        temp_phase_min = -2 * tm.pi * min_distance_Rx / wavelength
        temp_amp_min = wavelength / (4 * tm.pi * min_distance_Rx + eps1)

        #6.6 The normal vector of Rx is defined by the pixels
        nv_Rx = tm.vec3(normal_vector_pixels[pixel_idx,0], normal_vector_pixels[pixel_idx,1], normal_vector_pixels[pixel_idx,2])
        Ant_Rx = tm.vec3(Rx_position[0],Rx_position[1],Rx_position[2])

        theta_pixel = tm.acos(nv_Rx[2])
        phi_pixel = tm.atan2(nv_Rx[1], nv_Rx[0])

        #6.7 Rx_side_rendering
        if num_related_Ellipsoids_Rx >= 1:
            for j in ti.ndrange(num_related_Ellipsoids_Rx):

                #6.7.1 get target index from code
                key_Rx_idx = target_start_idx + j

                target_idx = ti.cast(Encoded_key_Rx[key_Rx_idx] & ti.u64(0xFFFFFF), ti.i32)

                nv_Tx = tm.vec3(filtered_normal_vector_Tx[target_idx,0], filtered_normal_vector_Tx[target_idx,1], filtered_normal_vector_Tx[target_idx,2])

                target_index = filtered_point_id_in_range_phi[target_idx]

                num_related_Ellipsoids[target_index] += 1

                #6.7.2 Calculate the SBH result
                dirs = nv_Tx
                diro = - tm.vec3(filtered_normal_vector_Rx[target_idx,0], filtered_normal_vector_Rx[target_idx,1], filtered_normal_vector_Rx[target_idx,2])
                Re_SH = vec136f([Ellipsoid_features[target_index,idx+9] for idx in ti.static(range(136))])
                Im_SH = vec136f([Ellipsoid_features[target_index,idx+145] for idx in ti.static(range(136))])
                Re_SHre = Func_Radiomap_136(deg, Re_SH, dirs, diro)
                Im_SHre = Func_Radiomap_136(deg, Im_SH, dirs, diro)
                Re_SH_act = tm.tanh(Re_SHre)/tm.sqrt(2.0)
                Im_SH_act = tm.tanh(Im_SHre)/tm.sqrt(2.0)

                xyz_3D_target = tm.vec3(Ellipsoid_position[target_index,0], Ellipsoid_position[target_index,1], Ellipsoid_position[target_index,2])

                #6.7.3 From features get Cov_matrices of all relevant Ellipsoids.
                q_Rx = tm.vec4([Ellipsoid_features[target_index, offset] for offset in ti.static(range(4))])
                q_Rx = q_Rx/q_Rx.norm()  # Activation of quaternion
                s_Rx = tm.vec3([Ellipsoid_features[target_index, offset] for offset in ti.static(range(4,7))])
                s_Rx = tm.exp(s_Rx)     # Activation of scale
                R_Rx = rotation_matrix_from_quaternion(q_Rx) # Rotation matrix of Cov
                S_Rx = Scale_matrix_from_scale_feature(s_Rx) # Scale matrix of Cov
                Cov_3D_Rx_target = R_Rx @ S_Rx @ S_Rx.transpose() @ R_Rx.transpose() # Cov matrix of 3D

                #6.7.4 Rotate and projection, get 2D positions and features
                xy_2D_Rx_target, Cov_2D_Rx_target,_ = Projection_2D(xyz_3D_target, Cov_3D_Rx_target, Ant_Rx, nv_Rx) # Projection to 2D

                conic_and_rescale_Rx_target = get_point_conic_and_rescale(Cov_2D_Rx_target)

                gaussian_alpha_target = get_point_probability_density_from_conic_and_rescale(
                        gaussian_mean=xy_2D_Rx_target,
                        conic_and_rescale=conic_and_rescale_Rx_target
                    )
                
                Alpha_target = Sigmoid(Ellipsoid_features[target_index, 7]) * gaussian_alpha_target

                Alpha_target = ti.min(Alpha_target, 0.99)

                complex_coefficient_target = softplus(Ellipsoid_features[target_index, 281])

                

                SBH = tm.vec2(Re_SH_act, Im_SH_act) 

                SBH_input_temp = tm.vec2(SBH_input[target_idx,0], SBH_input[target_idx,1])

                SBH_output = tm.cmul(SBH_input_temp, SBH) * Alpha_target * complex_coefficient_target

                temp_phase = temp_phase_min
                temp_amp = temp_amp_min

                #6.7.5 Calculating the related Ellipsoids
                for k in ti.ndrange(j):
                    
                    key_Rx_idx_k = target_start_idx + k

                    related_idx = ti.cast(Encoded_key_Rx[key_Rx_idx_k] & ti.u64(0xFFFFFF), ti.i32)

                    related_index = filtered_point_id_in_range_phi[related_idx]

                    xyz_3D_related = tm.vec3(Ellipsoid_position[related_index,0], Ellipsoid_position[related_index,1], Ellipsoid_position[related_index,2])

                    q_Rx = tm.vec4([Ellipsoid_features[related_index, offset] for offset in ti.static(range(4))])
                    q_Rx = q_Rx/q_Rx.norm()  # Activation of quaternion
                    s_Rx = tm.vec3([Ellipsoid_features[related_index, offset] for offset in ti.static(range(4,7))])
                    s_Rx = tm.exp(s_Rx)     # Activation of scale
                    R_Rx = rotation_matrix_from_quaternion(q_Rx) # Rotation matrix of Cov
                    S_Rx = Scale_matrix_from_scale_feature(s_Rx) # Scale matrix of Cov
                    Cov_3D_Rx_related = R_Rx @ S_Rx @ S_Rx.transpose() @ R_Rx.transpose() # Cov matrix of 3D

                    xy_2D_Rx_related, Cov_2D_Rx_related,_ = Projection_2D(xyz_3D_related, Cov_3D_Rx_related, Ant_Rx, nv_Rx)

                    conic_and_rescale_Rx_related = get_point_conic_and_rescale(Cov_2D_Rx_related)

                    gaussian_alpha_related = get_point_probability_density_from_conic_and_rescale(
                        gaussian_mean=xy_2D_Rx_related,
                        conic_and_rescale=conic_and_rescale_Rx_related
                    )

                    Alpha_related = Sigmoid(Ellipsoid_features[related_index, 7]) * gaussian_alpha_related

                    Alpha_related = ti.min(Alpha_related, 0.99)
                    
                    gamma = Sigmoid(Ellipsoid_features[related_index,8]) * wavelength * gaussian_alpha_related

                    #5.2.2 Update Temp_phase and Temp_amp
                    temp_phase += ( -2 * tm.pi * gamma / wavelength )
                    temp_amp *= (1-Alpha_related)
                
                temp_csi_target = tm.vec2(temp_amp * ti.cos(temp_phase), temp_amp * ti.sin(temp_phase))
                temp_csi_target_pixel = tm.cmul(temp_csi_target,SBH_output)

                csi_backward_buffer[key_Rx_idx,0] = temp_csi_target_pixel[0]
                csi_backward_buffer[key_Rx_idx,1] = temp_csi_target_pixel[1]

                ###Get the accumulated CSI for target Ellipsoids
                target_CSI = steering_vector_UPA(row=Rx_row, 
                        col=Rx_col, 
                        theta=theta_pixel,
                        phi=phi_pixel,
                        wavelength=wavelength, 
                        vertical_spacing=vertical_spacing, 
                        horizontal_spacing=horizontal_spacing, 
                        csi=temp_csi_target_pixel
                        )


                for k in ti.ndrange(Rx_row * Rx_col):
                    ti.atomic_add(accumulated_CSI_for_target_Ellipsoids[target_idx,k,0], target_CSI[k,0])
                    ti.atomic_add(accumulated_CSI_for_target_Ellipsoids[target_idx,k,1], target_CSI[k,1]) 
                
                ti.atomic_add(csi_without_steering[pixel_idx,0], temp_csi_target_pixel[0])
                ti.atomic_add(csi_without_steering[pixel_idx,1], temp_csi_target_pixel[1])
        
        csi = tm.vec2(csi_without_steering[pixel_idx,0], csi_without_steering[pixel_idx,1])

        #6.8 get csi_steeringvector
        csi_steeringvector = steering_vector_UPA(row=Rx_row, 
                        col=Rx_col, 
                        theta=theta_pixel,
                        phi=phi_pixel,
                        wavelength=wavelength, 
                        vertical_spacing=vertical_spacing, 
                        horizontal_spacing=horizontal_spacing, 
                        csi=csi
                        )
        
        #6.9 Sum up the CSI of all multipath
        for k in ti.ndrange(Rx_row * Rx_col):
            ti.atomic_add(total_csi[k,0], csi_steeringvector[k,0])
            ti.atomic_add(total_csi[k,1], csi_steeringvector[k,1]) 

@ti.kernel 
def get_keys_and_2D_features_LOS(
                                point_id_in_range: ti.types.ndarray(ti.i32, ndim=1),  # (N,)
                                Tx_position:ti.types.ndarray(ti.f32, ndim=1), #3
                                Rx_position:ti.types.ndarray(ti.f32, ndim=1), #3
                                Ellipsoid_position: ti.types.ndarray(ti.f32, ndim=2), #N*3
                                Distance_LOS: ti.types.ndarray(ti.f32, ndim=1),  #(N,1)
                                normal_vector: ti.types.ndarray(ti.f32, ndim=1),#(3)
                                ): 
    
    for related_idx in ti.ndrange(point_id_in_range.shape[0]):

        related_index = point_id_in_range[related_idx]

        nv_LOS = tm.vec3(normal_vector[0], normal_vector[1], normal_vector[2])
        Ant_Tx = tm.vec3(Tx_position[0],Tx_position[1],Tx_position[2])
        Ant_Rx = tm.vec3(Rx_position[0],Rx_position[1],Rx_position[2])

        #  Distance between Tx and Rx

        Distance_Tx_Rx = Distance3D(Ant_Tx, Ant_Rx, nv_LOS)

        # Ellipsoid's Distance
        xyz_3D_related = tm.vec3(Ellipsoid_position[related_index,0], 
                              Ellipsoid_position[related_index,1], Ellipsoid_position[related_index,2])
        
        Temp_Rx = Distance3D(xyz_3D_related, Ant_Rx, nv_LOS)


        if Temp_Rx > 0 and Temp_Rx < Distance_Tx_Rx:

            Distance_LOS[related_idx] = Temp_Rx


@ti.kernel
def Rotate_and_projection_LOS(
                            point_id_in_range: ti.types.ndarray(ti.i32, ndim=1),  # (N,)
                            Ellipsoid_position: ti.types.ndarray(ti.f32, ndim=2),  #（N,3）
                            Ellipsoid_features: ti.types.ndarray(ti.f32, ndim=2),  #feature （N,282）
                            Distance_LOS: ti.types.ndarray(ti.f32, ndim=1),  # （1,N）
                            Tx_position: ti.types.ndarray(ti.f32, ndim=1),
                            Rx_position: ti.types.ndarray(ti.f32, ndim=1),
                            normal_vector: ti.types.ndarray(ti.f32, ndim=1), 
                            Ellipsoid_position_2D_LOS: ti.types.ndarray(ti.f32, ndim=2),  # (N,2)
                            inv_cov_rescale_LOS: ti.types.ndarray(ti.f32, ndim=2),  # (N,4)
                            radius2D_LOS: ti.types.ndarray(ti.f32, ndim=1),  # (N,)
                            nonzeros_LOS: ti.types.ndarray(ti.i64, ndim=1),  # (N,)
                          ):  

    nv_Rx = tm.vec3(normal_vector[0], normal_vector[1], normal_vector[2])
    Ant_Rx = tm.vec3(Rx_position[0],Rx_position[1],Rx_position[2])

    for i in ti.ndrange(nonzeros_LOS.shape[0]):

        related_index = point_id_in_range[nonzeros_LOS[i]]

        q_Rx = tm.vec4([Ellipsoid_features[related_index, offset] for offset in ti.static(range(4))])
        q_Rx = q_Rx/q_Rx.norm()  # Activation of quaternion
        s_Rx = tm.vec3([Ellipsoid_features[related_index, offset] for offset in ti.static(range(4,7))])
        s_Rx = tm.exp(s_Rx)     # Activation of scale

        R_Rx = rotation_matrix_from_quaternion(q_Rx)
        S_Rx = Scale_matrix_from_scale_feature(s_Rx)
        Cov_3D_Rx = R_Rx @ S_Rx @ S_Rx.transpose() @ R_Rx.transpose()

        #2. Rotate and projection, get 2D positions and features
        xyz_3D = tm.vec3(Ellipsoid_position[related_index,0], Ellipsoid_position[related_index,1], Ellipsoid_position[related_index,2])

        
        xy_2D_Rx, Cov_2D_Rx,_ = Projection_2D(xyz_3D, Cov_3D_Rx, Ant_Rx, nv_Rx)
        Ellipsoid_position_2D_LOS[i,0] = xy_2D_Rx[0]
        Ellipsoid_position_2D_LOS[i,1] = xy_2D_Rx[1]

        #3. Get the inverse of Cov_2D and the rescale
        conic_and_rescale_Rx = get_point_conic_and_rescale(Cov_2D_Rx)
        for k in ti.static(range(4)):
            inv_cov_rescale_LOS[i,k] = conic_and_rescale_Rx[k]

        #4. get the radius of the 2D Ellipsoids
        lamdbda = (Cov_2D_Rx[0, 0] + Cov_2D_Rx[1, 1] +
                            ti.sqrt((Cov_2D_Rx[0, 0] - Cov_2D_Rx[1, 1]) * (Cov_2D_Rx[0, 0] - Cov_2D_Rx[1, 1]) + 4.0 * Cov_2D_Rx[0, 1] * Cov_2D_Rx[1, 0])) / 2.0
        radius2D_LOS[i] = 3.0 * ti.sqrt(lamdbda)

@ti.kernel
def Wireless_Rendering_LOS(  
                            Distance_LOS: ti.types.ndarray(ti.f32, ndim=1),  # (2,2)
                            LOS_Free_space_record: ti.types.ndarray(ti.f32, ndim=2),  # (2,2)
                            filtered_point_id_in_range_phi: ti.types.ndarray(ti.i32, ndim=1),  # (N,)      
                            Tx_position:ti.types.ndarray(ti.f32, ndim=1), #3
                            Rx_position:ti.types.ndarray(ti.f32, ndim=1), #3
                            Ellipsoid_position: ti.types.ndarray(ti.f32, ndim=2), #N*3
                            Ellipsoid_features: ti.types.ndarray(ti.f32, ndim=2),  #feature （N,282）
                            normal_vector: ti.types.ndarray(ti.f32, ndim=1),#(3,)
                            num_related_Ellipsoids:ti.types.ndarray(ti.i32, ndim=1),  #(N,)
                            wavelength:ti.f32,
                            total_csi_LOS:ti.types.ndarray(ti.f32, ndim=2),   # (Antenna_num, 2),
                            csi_without_steering_LOS:ti.types.ndarray(ti.f32, ndim=2),  # (1,2),
                            Rx_row: ti.i32,
                            Rx_col: ti.i32,
                            vertical_spacing: ti.f32,
                            horizontal_spacing: ti.f32,
                            ): 

    eps = 1e-10
    eps1 = 1e-6

    total_num_of_target_Ellipsoids = filtered_point_id_in_range_phi.shape[0] #num_elements

    temp_phase = 0.0
    temp_amp = 1.0

    #1 Get Distance between two Antennas

    nv = tm.vec3(normal_vector[0], normal_vector[1], normal_vector[2])
    Ant_Tx = tm.vec3(Tx_position[0],Tx_position[1],Tx_position[2])
    Ant_Rx = tm.vec3(Rx_position[0],Rx_position[1],Rx_position[2])

    Distance_Tx_Rx = Distance3D(Ant_Tx, Ant_Rx, nv)

    min_distance_Tx = Distance_Tx_Rx
    min_distance_Rx = Distance_Tx_Rx

    #2 Find the satisfied Ellipsoids and rendering

    for related_idx in ti.ndrange(total_num_of_target_Ellipsoids):

        related_index = filtered_point_id_in_range_phi[related_idx]
        num_related_Ellipsoids[related_index] += 1

        #From Distance perspective, filtering
        #####
        #2.1 Initialize the mask
        mask_distance_Rx = ti.int8(0)
        mask_projection_Rx = ti.int8(0)

        #2.2 From distance's perspective, filtering
        xyz_3D_related = tm.vec3(Ellipsoid_position[related_index,0], 
                            Ellipsoid_position[related_index,1], Ellipsoid_position[related_index,2])
    
        Related_Distance_Rx = Distance3D(xyz_3D_related, Ant_Rx, nv)

        if Related_Distance_Rx > 0 and ( ti.abs (Related_Distance_Rx - Distance_Tx_Rx) <= eps1 or Related_Distance_Rx < Distance_Tx_Rx): 
            mask_distance_Rx = ti.int8(1)

        if mask_distance_Rx == 0:
            continue
    
        #2.3 Rx_side_projection

        #2.3.1 From features get Cov_matrices of all relevant Ellipsoids.
        q_Rx = tm.vec4([Ellipsoid_features[related_index, offset] for offset in ti.static(range(4))])
        q_Rx = q_Rx/q_Rx.norm()  # Activation of quaternion
        s_Rx = tm.vec3([Ellipsoid_features[related_index, offset] for offset in ti.static(range(4,7))])
        s_Rx = tm.exp(s_Rx)     # Activation of scale

        R_Rx = rotation_matrix_from_quaternion(q_Rx)
        S_Rx = Scale_matrix_from_scale_feature(s_Rx)
        Cov_3D_Rx = R_Rx @ S_Rx @ S_Rx.transpose() @ R_Rx.transpose()

        #2. Rotate and projection, get 2D positions and features
    
        xy_2D_Rx, Cov_2D_Rx,_ = Projection_2D(xyz_3D_related, Cov_3D_Rx, Ant_Rx, nv)

        #4. get the radius of the 2D Ellipsoids
        lamdbda = (Cov_2D_Rx[0, 0] + Cov_2D_Rx[1, 1] +
                            ti.sqrt((Cov_2D_Rx[0, 0] - Cov_2D_Rx[1, 1]) * (Cov_2D_Rx[0, 0] - Cov_2D_Rx[1, 1]) + 4.0 * Cov_2D_Rx[0, 1] * Cov_2D_Rx[1, 0])) / 2.0
        radius2D_LOS = 3.0 * ti.sqrt(lamdbda)

        #2.3.4 Filtering according to the radius
        if ti.abs(xy_2D_Rx[0]) < radius2D_LOS and ti.abs(xy_2D_Rx[1]) < radius2D_LOS:
            mask_projection_Rx = ti.int8(1)

        ######

        ######
        #2.4 Start rendering for Valid_related_Ellipsoids

        if mask_distance_Rx == 1 and mask_projection_Rx == 1:

            Distance_LOS[related_idx] = Related_Distance_Rx
        
            #2.4.1 Get properties of related_Ellipsoid
            conic_and_rescale_Rx = get_point_conic_and_rescale(Cov_2D_Rx)

            gaussian_alpha = get_point_probability_density_from_conic_and_rescale(
                    gaussian_mean = xy_2D_Rx,
                    conic_and_rescale = conic_and_rescale_Rx
                )

            Alpha = Sigmoid(Ellipsoid_features[related_index, 7]) * gaussian_alpha

            Alpha = ti.min(Alpha, 0.99)
        
            gamma = Sigmoid(Ellipsoid_features[related_index,8]) * wavelength * gaussian_alpha

            #2.4.2 Update Temp_phase and Temp_amp
            temp_phase += ( -2 * tm.pi * gamma / wavelength )
            ti.atomic_mul(temp_amp, 1.0 - Alpha)

            #2.4.3 Update the min_distance
        
            min_distance_Tx = ti.atomic_min(min_distance_Tx, Distance_Tx_Rx - Related_Distance_Rx)
            min_distance_Rx = ti.atomic_min(min_distance_Rx, Related_Distance_Rx)

        #####    

    #4.1 get the csi of every multipaht (Euler's Equation)

    temp_phase += (-2 * tm.pi * Distance_Tx_Rx / wavelength)
    temp_amp *= wavelength/(4*tm.pi*Distance_Tx_Rx + eps)


    temp_csi = tm.vec2(temp_amp * ti.cos(temp_phase), temp_amp * ti.sin(temp_phase))
    csi_without_steering_LOS[0,0] = temp_csi[0]
    csi_without_steering_LOS[0,1] = temp_csi[1]

    #4.2 Multiply the steering vectors

    theta_target = tm.acos(nv[2])
    phi_target = tm.atan2(nv[1],nv[0])

    csi_steeringvector = steering_vector_UPA(row=Rx_row, 
                                    col=Rx_col, 
                                    theta=theta_target,
                                    phi=phi_target,
                                    wavelength=wavelength, 
                                    vertical_spacing=vertical_spacing, 
                                    horizontal_spacing=horizontal_spacing, 
                                    csi=temp_csi
                                    )

    #4.3 Sum up the CSI of all multipath
    for k in ti.ndrange(Rx_row * Rx_col):
        ti.atomic_add(total_csi_LOS[k,0], csi_steeringvector[k,0])
        ti.atomic_add(total_csi_LOS[k,1], csi_steeringvector[k,1])   

#     #######
@ti.kernel
def Filter_Ellipsoid_radius_LOS(Distance_LOS: ti.types.ndarray(ti.f32, ndim=1),#(N,)
                                Ellipsoid_position_2D_LOS: ti.types.ndarray(ti.f32, ndim=2),  # (N,2)
                                radius2D_LOS: ti.types.ndarray(ti.f32, ndim=1),  # (N,N)
                                ):  
    
    for i in ti.ndrange( Distance_LOS.shape[0]):

        if ti.abs(Ellipsoid_position_2D_LOS[i,0]) > radius2D_LOS[i] or ti.abs(Ellipsoid_position_2D_LOS[i,1]) > radius2D_LOS[i]:

            Distance_LOS[i] = 0.0

@ti.kernel
def get_grad_CSI(
                    grad_Spectrum_pred: ti.types.ndarray(ti.f32, ndim=1), # (180*180,)
                    grad_result:ti.types.ndarray(ti.f32, ndim=3), #(180*180,Num_of_Antennas,2)
                    grad_CSI:ti.types.ndarray(ti.f32, ndim=2),  # (Num_of_Antennas, 2)
):
    for i in ti.ndrange(grad_result.shape[0]):
        for j in ti.ndrange(grad_result.shape[1]):
            grad_CSI[j,0] += grad_result[i,j,0] * grad_Spectrum_pred[i]
            grad_CSI[j,1] += grad_result[i,j,1] * grad_Spectrum_pred[i]

@ti.kernel
def gaussian_backward(
                            Ellipsoid_position: ti.types.ndarray(ti.f32, ndim=2),  #（N,3）
                            Ellipsoid_features: ti.types.ndarray(ti.f32, ndim=2),  #feature （N,282）
                            point_id_in_range: ti.types.ndarray(ti.i32, ndim=1),  # (N,)
                            filtered_point_id_in_range_phi: ti.types.ndarray(ti.i32, ndim=1),  # (M,)
                            Tx_position: ti.types.ndarray(ti.f32, ndim=1),
                            Rx_position: ti.types.ndarray(ti.f32, ndim=1),
                            csi:ti.types.ndarray(ti.f32, ndim=2),  # (num_of_pixels, 2) 
                            grad_CSI:ti.types.ndarray(ti.f32, ndim=2),  # (Num_of_Antennas, 2)
                            csi_backward_buffer:ti.types.ndarray(ti.f32, ndim=2),  # (M, 2)
                            Encoded_key_Tx:ti.types.ndarray(ti.i64, ndim=1),  # (total_count_Tx,)
                            Encoded_key_Rx:ti.types.ndarray(ti.i64, ndim=1),  # (total_count_Rx,)
                            start_end_idx_Tx:ti.types.ndarray(ti.i32, ndim=2),  # (M, 2)
                            start_end_idx_Rx:ti.types.ndarray(ti.i32, ndim=2),  # (num_of_pixels, 2)

                            grad_Ellipsoid_position:ti.types.ndarray(ti.f32, ndim=2),  # (N, 3)
                            grad_Ellipsoid_features:ti.types.ndarray(ti.f32, ndim=2),  # (N, X)
                            magnitude_grad_uv:ti.types.ndarray(ti.f32, ndim=1),  # (N,)
                            filtered_normal_vector_Tx:ti.types.ndarray(ti.f32, ndim=2),  # (M,3)
                            filtered_normal_vector_Rx:ti.types.ndarray(ti.f32, ndim=2),  # (M,3)
                            normal_vector_pixels:ti.types.ndarray(ti.f32, ndim=2),  # (num_pixels,3)
                            Target_grad_3D_position:ti.types.ndarray(ti.f32, ndim=2),  # (N, 3)
                            accumulated_CSI_for_target_Ellipsoids:ti.types.ndarray(ti.f32, ndim=3),  # (M, Num_of_Antennas, 2)
                            SBH_input:ti.types.ndarray(ti.f32, ndim=2),  # (M, 2)

                            depth_to_sort_key_scale:ti.f32,
                            max_sh_band:ti.i32,
                            deg:ti.i32,
                            wavelength:ti.f32,
                            Rx_row: ti.i32,
                            Rx_col: ti.i32,
                            vertical_spacing: ti.f32,
                            horizontal_spacing: ti.f32,
                                        ):  # 

    dL_dCSI = mat16x2f([
        [grad_CSI[0,0], grad_CSI[0,1]],
        [grad_CSI[1,0], grad_CSI[1,1]],
        [grad_CSI[2,0], grad_CSI[2,1]],
        [grad_CSI[3,0], grad_CSI[3,1]],
        [grad_CSI[4,0], grad_CSI[4,1]],
        [grad_CSI[5,0], grad_CSI[5,1]],
        [grad_CSI[6,0], grad_CSI[6,1]],
        [grad_CSI[7,0], grad_CSI[7,1]],
        [grad_CSI[8,0], grad_CSI[8,1]],
        [grad_CSI[9,0], grad_CSI[9,1]],
        [grad_CSI[10,0], grad_CSI[10,1]],
        [grad_CSI[11,0], grad_CSI[11,1]],
        [grad_CSI[12,0], grad_CSI[12,1]],
        [grad_CSI[13,0], grad_CSI[13,1]],
        [grad_CSI[14,0], grad_CSI[14,1]],
        [grad_CSI[15,0], grad_CSI[15,1]]
    ])

    eps = 1e-6
    eps1 = 1e-10

    total_pairs_Rx = Encoded_key_Rx.shape[0]
    

    # Get the csi_for_backward

    for key_Rx_idx in ti.ndrange(total_pairs_Rx):

        #7.1 Firstly, get the target_idx information

        key_Rx = Encoded_key_Rx[key_Rx_idx]
        pixel_idx = ti.cast( (key_Rx >> 40), ti.i32 )

        target_start_idx = start_end_idx_Rx[pixel_idx, 0]
        target_end_idx = start_end_idx_Rx[pixel_idx, 1]
        num_related_Ellipsoids_pixel = target_end_idx - target_start_idx
        if num_related_Ellipsoids_pixel == 0:
            continue

        #7.3 The normal vector of Rx is defined by the pixels
        nv_Rx_pixel = tm.vec3(normal_vector_pixels[pixel_idx,0], normal_vector_pixels[pixel_idx,1], normal_vector_pixels[pixel_idx,2])
        Ant_Tx = tm.vec3(Tx_position[0],Tx_position[1],Tx_position[2])
        Ant_Rx = tm.vec3(Rx_position[0],Rx_position[1],Rx_position[2])

        #7.3.1 Get the dL_dcsi
        theta_pixel = tm.acos(nv_Rx_pixel[2])
        phi_pixel = tm.atan2(nv_Rx_pixel[1], nv_Rx_pixel[0])

        steering_vector_conj = get_steering_vector_conj(row=Rx_row, 
                                        col=Rx_col, 
                                        theta=theta_pixel,
                                        phi=phi_pixel,
                                        wavelength=wavelength, 
                                        vertical_spacing=vertical_spacing, 
                                        horizontal_spacing=horizontal_spacing
                        )

        dL_dcsi = tm.vec2(0.0, 0.0)
        # 7.3.2 get the gradient of csi
        for k in ti.ndrange(16):
            dL_dcsi[0] += 2.0*tm.cmul(dL_dCSI[k,:], steering_vector_conj[k,:])[0]
            dL_dcsi[1] += 2.0*tm.cmul(dL_dCSI[k,:], steering_vector_conj[k,:])[1]
        
        ### if it is the last idx of pixel, go free space backward.
        if key_Rx_idx == target_end_idx - 1:
            #7.2 Get the free space loss first
            key_Rx_min = Encoded_key_Rx[target_end_idx - 1]
            min_distance_Rx_scaled = ti.cast( (key_Rx_min >> 24) & ti.u64(0xFFFF), ti.f32)
            min_distance_Rx = min_distance_Rx_scaled / depth_to_sort_key_scale

            #7.3.3 get the Free Space Loss first

            min_target_idx_Rx = ti.cast( key_Rx_min & ti.u64(0xFFFFFF), ti.i32)

            min_target_index_Rx = filtered_point_id_in_range_phi[min_target_idx_Rx]

            csi_without_steering = tm.vec2(csi[pixel_idx,0], csi[pixel_idx,1])

            Free_space_Rx = tm.vec2(wavelength/(4*tm.pi*min_distance_Rx + eps1)*tm.cos(-2 * tm.pi * min_distance_Rx / wavelength), 
                                    wavelength/(4*tm.pi*min_distance_Rx + eps1)*tm.sin(-2 * tm.pi * min_distance_Rx / wavelength))
            
            dcsi_dFree_space_Rx = tm.cdiv(csi_without_steering, Free_space_Rx)
            dcsi_dFree_space_Rx_conj = tm.vec2(dcsi_dFree_space_Rx[0], -dcsi_dFree_space_Rx[1])

            dL_dFree_space_Rx = tm.cmul(dL_dcsi, dcsi_dFree_space_Rx_conj)

            dFree_Space_Rx_dR = -wavelength/(4*tm.pi*min_distance_Rx**2 + eps1) * tm.vec2(tm.cos(-2 * tm.pi * min_distance_Rx / wavelength), tm.sin(-2 * tm.pi * min_distance_Rx / wavelength))+\
                                wavelength/(4*tm.pi*min_distance_Rx + eps1) *\
                                tm.cmul(tm.vec2(tm.cos(-2 * tm.pi * min_distance_Rx / wavelength), tm.sin(-2 * tm.pi * min_distance_Rx / wavelength)),
                                        tm.vec2(0.0, -2 * tm.pi / wavelength))
            
            dFree_Space_Rx_dR_conj = tm.vec2(dFree_Space_Rx_dR[0], -dFree_Space_Rx_dR[1])

            #7.3.4 Get the gradient of min_Distance
            dL_dR = 2.0 * tm.cmul(dL_dFree_space_Rx, dFree_Space_Rx_dR_conj)[0]  #R is equal to z after rotation

            #7.3.5 Get the gradient of position
            
            T = get_rotation_matrix(nv_Rx_pixel)
            dR_dposition = tm.vec3(T[2,0], T[2,1], T[2,2])
            dL_dposition_Fs_Rx = dL_dR * dR_dposition

            #7.3.6 Update the gradient of position from the prospective of Free Space

            for k in ti.static(range(3)):
                ti.atomic_add(grad_Ellipsoid_position[min_target_index_Rx,k], dL_dposition_Fs_Rx[k])

        #7.4 Rx_side_rendering
        # SBH_mp

        #7.4.1 get target index from code

        target_idx = ti.cast(key_Rx & ti.u64(0xFFFFFF), ti.i32)

        nv_Tx = tm.vec3(filtered_normal_vector_Tx[target_idx,0], filtered_normal_vector_Tx[target_idx,1], filtered_normal_vector_Tx[target_idx,2])

        target_index = filtered_point_id_in_range_phi[target_idx]

        #7.4.2 Calculate the SBH result
        dirs = nv_Tx
        diro = - tm.vec3(filtered_normal_vector_Rx[target_idx,0], filtered_normal_vector_Rx[target_idx,1], filtered_normal_vector_Rx[target_idx,2])
        Re_SH = vec136f([Ellipsoid_features[target_index,idx+9] for idx in ti.static(range(136))])
        Im_SH = vec136f([Ellipsoid_features[target_index,idx+145] for idx in ti.static(range(136))])
        Re_SHre = Func_Radiomap_136(deg, Re_SH, dirs, diro)
        Im_SHre = Func_Radiomap_136(deg, Im_SH, dirs, diro)
        Re_SH_act = tm.tanh(Re_SHre)/tm.sqrt(2.0)
        Im_SH_act = tm.tanh(Im_SHre)/tm.sqrt(2.0)

        xyz_3D_target = tm.vec3(Ellipsoid_position[target_index,0], Ellipsoid_position[target_index,1], Ellipsoid_position[target_index,2])

        #7.4.3 From features get Cov_matrices of all relevant Ellipsoids.
        q_Rx = tm.vec4([Ellipsoid_features[target_index, offset] for offset in ti.static(range(4))])
        q_Rx = q_Rx/q_Rx.norm()  # Activation of quaternion
        s_Rx = tm.vec3([Ellipsoid_features[target_index, offset] for offset in ti.static(range(4,7))])
        s_Rx = tm.exp(s_Rx)     # Activation of scale
        R_Rx = rotation_matrix_from_quaternion(q_Rx) # Rotation matrix of Cov
        S_Rx = Scale_matrix_from_scale_feature(s_Rx) # Scale matrix of Cov
        Cov_3D_Rx_target = R_Rx @ S_Rx @ S_Rx.transpose() @ R_Rx.transpose() # Cov matrix of 3D

        #7.4.4 Rotate and projection, get 2D positions and features
        xy_2D_Rx_target, Cov_2D_Rx_target,_ = Projection_2D(xyz_3D_target, Cov_3D_Rx_target, Ant_Rx, nv_Rx_pixel) # Projection to 2D

        conic_and_rescale_Rx_target = get_point_conic_and_rescale(Cov_2D_Rx_target)

        gaussian_alpha_target = get_point_probability_density_from_conic_and_rescale(
                gaussian_mean=xy_2D_Rx_target,
                conic_and_rescale=conic_and_rescale_Rx_target
            )
        
        Alpha_target = Sigmoid(Ellipsoid_features[target_index, 7]) * gaussian_alpha_target

        Alpha_target = ti.min(Alpha_target, 0.99)

        complex_coefficient_target = softplus(Ellipsoid_features[target_index, 281])


        SBH = tm.vec2(Re_SH_act, Im_SH_act) 

        num_related_Ellipsoids_Rx = key_Rx_idx - target_start_idx

        csi_for_backward = tm.vec2(csi_backward_buffer[key_Rx_idx,0],csi_backward_buffer[key_Rx_idx,1])

        #7.5: Start_rendering_Rx
        for j in ti.ndrange(num_related_Ellipsoids_Rx):

            #7.5 Start_backward_Rx
            #7.5.1 Get the Alpha & Gamma of related_index first
            key_Rx_related = target_start_idx + j

            related_idx = ti.cast(Encoded_key_Rx[key_Rx_related] & ti.u64(0xFFFFFF), ti.i32)

            related_index = filtered_point_id_in_range_phi[related_idx]

            xyz_3D_related = tm.vec3(Ellipsoid_position[related_index,0], Ellipsoid_position[related_index,1], Ellipsoid_position[related_index,2])

            q_Rx = tm.vec4([Ellipsoid_features[related_index, offset] for offset in ti.static(range(4))])
            q_Rx = q_Rx/q_Rx.norm()  # Activation of quaternion
            s_Rx = tm.vec3([Ellipsoid_features[related_index, offset] for offset in ti.static(range(4,7))])
            s_Rx = tm.exp(s_Rx)     # Activation of scale
            R_Rx = rotation_matrix_from_quaternion(q_Rx) # Rotation matrix of Cov
            S_Rx = Scale_matrix_from_scale_feature(s_Rx) # Scale matrix of Cov
            Cov_3D_Rx_related = R_Rx @ S_Rx @ S_Rx.transpose() @ R_Rx.transpose() # Cov matrix of 3D

            xy_2D_Rx_related, Cov_2D_Rx_related,_ = Projection_2D(xyz_3D_related, Cov_3D_Rx_related, Ant_Rx, nv_Rx_pixel)

            inv_cov_rescale = get_point_conic_and_rescale(Cov_2D_Rx_related)

            Ellipsoid_exp, d_exp_d_xy_2D, d_exp_d_cov_2D = grad_exp_from_conic_and_rescale(
                xy_2D=xy_2D_Rx_related,
                conic_and_rescale=inv_cov_rescale,
            ) 

            alpha_after_activation = Sigmoid(Ellipsoid_features[related_index,7])
            gamma_after_activation = Sigmoid(Ellipsoid_features[related_index,8])

            Alpha = alpha_after_activation * Ellipsoid_exp
            Gamma = gamma_after_activation * wavelength * Ellipsoid_exp

            Alpha = ti.min(Alpha, 0.99)

            dcsi_dAlpha_conj = tm.vec2(-csi_for_backward[0] / (1.0 - Alpha), csi_for_backward[1] / (1.0 - Alpha))

            dL_dAlpha = 2.0 * tm.cmul(dL_dcsi,dcsi_dAlpha_conj)[0]

            #7.5.2 Get the gradient of alpha after activation
            d_Alpha_d_alpha_after_activation = Ellipsoid_exp 
            dL_dalpha_after_activation = dL_dAlpha * d_Alpha_d_alpha_after_activation

            #7.5.3 Get the gradient of alpha
            d_alpha_after_activation_d_alpha = (1.0-alpha_after_activation) * alpha_after_activation
            #7.5.4 Update the gradient of alpha
            dL_dalpha = dL_dalpha_after_activation * d_alpha_after_activation_d_alpha
            ti.atomic_add(grad_Ellipsoid_features[related_index,7], dL_dalpha)

            #7.5.5 Get the gradient of gamma

            #7.5.6 Get the gradient of Gamma_exp
            phase_shift = tm.vec2(tm.cos(-2 * tm.pi * Gamma / wavelength), tm.sin(-2 * tm.pi * Gamma / wavelength))

            dcsi_dexp_Gamma = tm.cdiv(csi_for_backward, phase_shift)
            dcsi_dexp_Gamma_conj = tm.vec2(dcsi_dexp_Gamma[0], -dcsi_dexp_Gamma[1])
            dL_dexp_Gamma = tm.cmul(dL_dcsi, dcsi_dexp_Gamma_conj)

            #7.5.7 Get the gradient of Gamma
            dexp_Gamma_dGamma_temp = tm.vec2(0.0, -2 * tm.pi / wavelength)
            dexp_Gamma_dGamma = tm.cmul(dexp_Gamma_dGamma_temp, phase_shift)
            dexp_Gamma_dGamma_conj = tm.vec2(dexp_Gamma_dGamma[0], -dexp_Gamma_dGamma[1])
            dL_dGamma = 2.0 * tm.cmul(dL_dexp_Gamma, dexp_Gamma_dGamma_conj)[0]

            #7.5.8 Get the gradient of gamma after activation
            d_Gamma_d_gamma_after_activation = Ellipsoid_exp * wavelength
            dL_dgamma_after_activation = dL_dGamma * d_Gamma_d_gamma_after_activation

            #7.5.9 Get the gradient of gamma
            d_gamma_after_activation_d_gamma = (1.0-gamma_after_activation) * gamma_after_activation
            dL_dgamma = dL_dgamma_after_activation * d_gamma_after_activation_d_gamma

            #7.5.10 Update the gradient of gamma
            ti.atomic_add(grad_Ellipsoid_features[related_index,8], dL_dgamma)

            #7.5.11 Get the gradient of positions from the prospective of gaussian_exp
            #7.5.12 Get the gradient of gaussian_exp
            dL_dgaussian_exp = dL_dGamma * (gamma_after_activation * wavelength) + dL_dAlpha * alpha_after_activation

            #7.5.13 Get the gradient of xy_2D
            dL_dxy_2D = dL_dgaussian_exp * d_exp_d_xy_2D

            magnitude_grad_xy2D = tm.sqrt(dL_dxy_2D[0]**2 + dL_dxy_2D[1]**2)

            ti.atomic_add(magnitude_grad_uv[related_index], magnitude_grad_xy2D)

            #7.5.14 Get the gradient of position3D
            d_xy_2D_d_pos_3D = project_Rotation_jacobian(normal_vector = nv_Rx_pixel)
            dL_dpos_3D = dL_dxy_2D @ d_xy_2D_d_pos_3D
            for k in ti.static(range(3)):
                ti.atomic_add(grad_Ellipsoid_position[related_index,k], dL_dpos_3D[k])
                ti.atomic_add(Target_grad_3D_position[related_index,k], dL_dpos_3D[k])
            
            #7.5.15 Get the gradient of q,s from the prospective of gaussian_exp
            #7.5.16 Get the gradient of cov_2D
            dL_dcov_2D_unflated = dL_dgaussian_exp * d_exp_d_cov_2D
            dL_dcov_2D = tm.vec4(dL_dcov_2D_unflated[0,0],
                                    dL_dcov_2D_unflated[0,1],
                                    dL_dcov_2D_unflated[1,0],
                                    dL_dcov_2D_unflated[1,1]) #flatten

            cov_rotation=tm.vec4([Ellipsoid_features[related_index, 0],Ellipsoid_features[related_index, 1],\
                Ellipsoid_features[related_index, 2],Ellipsoid_features[related_index, 3]])
        
            cov_scale=tm.vec3([Ellipsoid_features[related_index, 4],Ellipsoid_features[related_index, 5],\
                                Ellipsoid_features[related_index, 6]])

            #7.5.17 Get the gradient of q, s
            d_cov_2D_d_q, d_cov_2D_d_s=project_covariance_jacobian(
                                        direct=nv_Rx_pixel,
                                        cov_rotation=cov_rotation,
                                        cov_scale=cov_scale,)
            dL_dq = dL_dcov_2D @ d_cov_2D_d_q
            dL_ds = dL_dcov_2D @ d_cov_2D_d_s

            for k in ti.static(range(4)):
                ti.atomic_add(grad_Ellipsoid_features[related_index, k], dL_dq[k])
        
            for k in ti.static(range(3)):
                ti.atomic_add(grad_Ellipsoid_features[related_index, k+4], dL_ds[k])
 
        #7.8 Updating the gradient of SBH_factor
        dcsi_dSBH = tm.cdiv(csi_for_backward, SBH)
        dcsi_dSBH_conj = tm.vec2(dcsi_dSBH[0], -dcsi_dSBH[1])
        dL_dSBH = tm.cmul(dL_dcsi, dcsi_dSBH_conj)

        #7.8.1 Get the gradient of real and imaginary part of SBH
        dL_dRe_SH_act = (2.0 * tm.cmul(dL_dSBH, tm.vec2(1.0, 0.0))[0])/tm.sqrt(2.0)
        dL_dIm_SH_act = (2.0 * tm.cmul(dL_dSBH, tm.vec2(0.0, -1.0))[0])/tm.sqrt(2.0)

        #7.8.2 Get the gradient of unactivated SBH
        dRe_SH_act_dRe_SHre = 1.0 - 2.0*Re_SH_act**2
        dIm_SH_act_dIm_SHre = 1.0 - 2.0*Im_SH_act**2  #(tanh(x))' = 1 - tanh^2(x)

        dL_dRe_SHre = dL_dRe_SH_act * dRe_SH_act_dRe_SHre
        dL_dIm_SHre = dL_dIm_SH_act * dIm_SH_act_dIm_SHre

        #7.8.3 Get the gradient of SBH_vector
        dRe_SHre_dRe_SH = Func_Calcbackgrad(dirs,diro)
        dIm_SHre_dIm_SH = dRe_SHre_dRe_SH
        dL_dRe_SH = dL_dRe_SHre * dRe_SHre_dRe_SH
        dL_dIm_SH = dL_dIm_SHre * dIm_SHre_dIm_SH


        #7.8.4 Update the gradient of SBH_vector
        for k in range(136):
            ti.atomic_add(grad_Ellipsoid_features[target_index,k+9], dL_dRe_SH[k])
            ti.atomic_add(grad_Ellipsoid_features[target_index,k+145], dL_dIm_SH[k])

        #7.8.5 Get the gradient of complex_coeffient of target_Ellipsoid

        dcsi_dcoefficient_conj = tm.vec2(csi_for_backward[0] / complex_coefficient_target, -csi_for_backward[1] / complex_coefficient_target)

        dL_dcoefficient_after_activation = 2.0 * tm.cmul(dL_dcsi, dcsi_dcoefficient_conj)[0]

        ## softplus's backward
        d_coefficient_after_activation_d_coefficient = 1.0 / (1.0 + ti.exp(-Ellipsoid_features[target_index, 281])) # softplus's derivative
        #d_coefficient_after_activation_d_coefficient = ti.exp(Ellipsoid_features[target_index, 281])
        dL_dcoefficient = dL_dcoefficient_after_activation * d_coefficient_after_activation_d_coefficient
        ti.atomic_add(grad_Ellipsoid_features[target_index, 281], dL_dcoefficient)

        #7.9 Get the gradient of alpha from target_Ellipsoid
        alpha_after_activation_target = Sigmoid(Ellipsoid_features[target_index,7])

        inv_cov_rescale_target = get_point_conic_and_rescale(Cov_2D_Rx_target)

        Ellipsoid_exp_target, d_exp_d_xy_2D_target, d_exp_d_cov_2D_target = grad_exp_from_conic_and_rescale(
            xy_2D=xy_2D_Rx_target,
            conic_and_rescale=inv_cov_rescale_target,
        )
        
        #Ellipsoid_exp_target is Nan

        dcsi_dAlpha_conj_target = tm.vec2(csi_for_backward[0] / Alpha_target, -csi_for_backward[1] / Alpha_target)

        dL_dAlpha_target = 2.0 * tm.cmul(dL_dcsi,dcsi_dAlpha_conj_target)[0]

        #7.9.1 Get the gradient of alpha after activation
        d_Alpha_d_alpha_after_activation_target = Ellipsoid_exp_target

        dL_dalpha_after_activation_target = dL_dAlpha_target * d_Alpha_d_alpha_after_activation_target

        #7.9.2 Get the gradient of alpha
        d_alpha_after_activation_d_alpha_target = (1.0-alpha_after_activation_target) * alpha_after_activation_target
        #7.9.3 Update the gradient of alpha
        dL_dalpha_target = dL_dalpha_after_activation_target * d_alpha_after_activation_d_alpha_target
        ti.atomic_add(grad_Ellipsoid_features[target_index,7], dL_dalpha_target)

        dL_dgaussian_exp_target = dL_dAlpha_target * alpha_after_activation_target

        #7.9.4 Get the gradient of xy_2D
        dL_dxy_2D_target = dL_dgaussian_exp_target * d_exp_d_xy_2D_target

        magnitude_grad_xy2D_target = tm.sqrt(dL_dxy_2D_target[0]**2 + dL_dxy_2D_target[1]**2)

        ti.atomic_add(magnitude_grad_uv[target_index], magnitude_grad_xy2D_target)


        #7.9.5 Get the gradient of position3D
        d_xy_2D_d_pos_3D_target = project_Rotation_jacobian(normal_vector = nv_Rx_pixel)
        dL_dpos_3D_target = dL_dxy_2D_target @ d_xy_2D_d_pos_3D_target

        for k in ti.static(range(3)):
            ti.atomic_add(grad_Ellipsoid_position[target_index,k], dL_dpos_3D_target[k])
            ti.atomic_add(Target_grad_3D_position[target_index,k], dL_dpos_3D_target[k])


        #7.9.6 Get the gradient of cov_2D

        dL_dcov_2D_unflated_target = dL_dgaussian_exp_target * d_exp_d_cov_2D_target
        dL_dcov_2D_target = tm.vec4(   dL_dcov_2D_unflated_target[0,0],
                                dL_dcov_2D_unflated_target[0,1],
                                dL_dcov_2D_unflated_target[1,0],
                                dL_dcov_2D_unflated_target[1,1]) #flatten

        cov_rotation_target=tm.vec4([Ellipsoid_features[target_index, 0],Ellipsoid_features[target_index, 1],\
            Ellipsoid_features[target_index, 2],Ellipsoid_features[target_index, 3]])
    
        cov_scale_target=tm.vec3([Ellipsoid_features[target_index, 4],Ellipsoid_features[target_index, 5],\
                            Ellipsoid_features[target_index, 6]])
        #7.9.7 Get the gradient of q, s
        d_cov_2D_d_q_target, d_cov_2D_d_s_target = project_covariance_jacobian(
                                    direct=nv_Rx_pixel,
                                    cov_rotation=cov_rotation_target,
                                    cov_scale=cov_scale_target,)
        dL_dq_target = dL_dcov_2D_target @ d_cov_2D_d_q_target
        dL_ds_target = dL_dcov_2D_target @ d_cov_2D_d_s_target

        for k in ti.static(range(4)):
            ti.atomic_add(grad_Ellipsoid_features[target_index, k], dL_dq_target[k])
    
        for k in ti.static(range(3)):
            ti.atomic_add(grad_Ellipsoid_features[target_index, k+4], dL_ds_target[k])

########### backward for Tx
    for target_idx in ti.ndrange(filtered_point_id_in_range_phi.shape[0]):
        Ant_Tx = tm.vec3(Tx_position[0],Tx_position[1],Tx_position[2])
        nv_Tx = tm.vec3(filtered_normal_vector_Tx[target_idx,0], filtered_normal_vector_Tx[target_idx,1], filtered_normal_vector_Tx[target_idx,2])
        #7.6 Start_backward_Tx
        #7.6.1 get target index from code
        target_start_idx_Tx = start_end_idx_Tx[target_idx, 0]
        target_end_idx_Tx = start_end_idx_Tx[target_idx, 1]
        num_related_Ellipsoids_Tx = target_end_idx_Tx - target_start_idx_Tx

        if num_related_Ellipsoids_Tx == 0:
            continue

        accumulated_CSI_target_temp = mat16x2f(0.0)

        for k in range(Rx_col*Rx_row):
            accumulated_CSI_target_temp[k,0] = accumulated_CSI_for_target_Ellipsoids[target_idx,k,0]
            accumulated_CSI_target_temp[k,1] = accumulated_CSI_for_target_Ellipsoids[target_idx,k,1]
        
        dCSI_dSBH_input_conj = mat16x2f(0.0)
        
        SBH_input_temp = tm.vec2(SBH_input[target_idx,0], SBH_input[target_idx,1])

        for k in range(Rx_col*Rx_row):
            dCSI_dSBH_input_conj[k,:] = tm.cdiv(accumulated_CSI_target_temp[k,:], SBH_input_temp)
            dCSI_dSBH_input_conj[k,1] = -dCSI_dSBH_input_conj[k,1]

        dL_dSBH_input = tm.vec2(0.0,0.0)

        for k in range(Rx_col*Rx_row):
            dL_dSBH_input[0] += 2.0*tm.cmul(dCSI_dSBH_input_conj[k,:],dL_dCSI[k,:])[0]
            dL_dSBH_input[1] += 2.0*tm.cmul(dCSI_dSBH_input_conj[k,:],dL_dCSI[k,:])[1]
        
        for k in ti.ndrange(num_related_Ellipsoids_Tx):

            #7.6.2 get target index from code
            key_Tx_related = target_start_idx_Tx + k

            related_idx = ti.cast(Encoded_key_Tx[key_Tx_related] & ti.u64(0xFFFFFF), ti.i32)

            related_index = point_id_in_range[related_idx]

            #7.6.3 Get the Alpha & Gamma of related_index first
            xyz_3D_related = tm.vec3(Ellipsoid_position[related_index,0], Ellipsoid_position[related_index,1], Ellipsoid_position[related_index,2])

            #7.6.4 From features get Cov_matrices of all relevant Ellipsoids.
            q_Tx = tm.vec4([Ellipsoid_features[related_index, offset] for offset in ti.static(range(4))])
            q_Tx = q_Tx/q_Tx.norm()  # Activation of quaternion
            s_Tx = tm.vec3([Ellipsoid_features[related_index, offset] for offset in ti.static(range(4,7))])
            s_Tx = tm.exp(s_Tx)     # Activation of scale
            R_Tx = rotation_matrix_from_quaternion(q_Tx) # Rotation matrix of Cov
            S_Tx = Scale_matrix_from_scale_feature(s_Tx) # Scale matrix of Cov
            Cov_3D_Tx = R_Tx @ S_Tx @ S_Tx.transpose() @ R_Tx.transpose() # Cov matrix of 3D

            #7.6.5 Rotate and projection, get 2D positions and features
            xy_2D_Tx, Cov_2D_Tx,_ = Projection_2D(xyz_3D_related, Cov_3D_Tx, Ant_Tx, nv_Tx) # Projection to 2D'

            inv_cov_rescale = get_point_conic_and_rescale(Cov_2D_Tx)

            Ellipsoid_exp, d_exp_d_xy_2D, d_exp_d_cov_2D = grad_exp_from_conic_and_rescale(
                xy_2D=xy_2D_Tx,
                conic_and_rescale=inv_cov_rescale,
            )

            alpha_after_activation = Sigmoid(Ellipsoid_features[related_index,7])
            gamma_after_activation = Sigmoid(Ellipsoid_features[related_index,8])

            Alpha = alpha_after_activation * Ellipsoid_exp
            Gamma = gamma_after_activation * wavelength * Ellipsoid_exp

            dSBH_input_dAlpha_conj = tm.vec2(-SBH_input_temp[0] / (1.0 - Alpha), SBH_input_temp[1] / (1.0 - Alpha))

            dL_dAlpha = 2.0 * tm.cmul(dL_dSBH_input,dSBH_input_dAlpha_conj)[0]

            #2.2.2 Get the gradient of alpha after activation
            d_Alpha_d_alpha_after_activation = Ellipsoid_exp 
            dL_dalpha_after_activation = dL_dAlpha * d_Alpha_d_alpha_after_activation

            #2.2.3 Get the gradient of alpha
            d_alpha_after_activation_d_alpha = (1.0-alpha_after_activation) * alpha_after_activation
            #2.2.4 Update the gradient of alpha
            dL_dalpha = dL_dalpha_after_activation * d_alpha_after_activation_d_alpha
            ti.atomic_add(grad_Ellipsoid_features[related_index,7], dL_dalpha)

            #2.3 Get the gradient of gamma
            #2.3.1 Get the gradient of Gamma_exp
            phase_shift = tm.vec2(tm.cos(-2 * tm.pi * Gamma / wavelength), tm.sin(-2 * tm.pi * Gamma / wavelength))

            dSBH_input_dexp_Gamma = tm.cdiv(SBH_input_temp, phase_shift)
            dSBH_input_dexp_Gamma_conj = tm.vec2(dSBH_input_dexp_Gamma[0], -dSBH_input_dexp_Gamma[1])
            dL_dexp_Gamma = tm.cmul(dL_dSBH_input, dSBH_input_dexp_Gamma_conj)

            #2.3.2 Get the gradient of Gamma
            dexp_Gamma_dGamma_temp = tm.vec2(0.0, -2 * tm.pi / wavelength)
            dexp_Gamma_dGamma = tm.cmul(dexp_Gamma_dGamma_temp, phase_shift)
            dexp_Gamma_dGamma_conj = tm.vec2(dexp_Gamma_dGamma[0], -dexp_Gamma_dGamma[1])
            dL_dGamma = 2.0 * tm.cmul(dL_dexp_Gamma, dexp_Gamma_dGamma_conj)[0]

            #2.3.3 Get the gradient of gamma after activation
            d_Gamma_d_gamma_after_activation = Ellipsoid_exp * wavelength
            dL_dgamma_after_activation = dL_dGamma * d_Gamma_d_gamma_after_activation

            #2.3.4 Get the gradient of gamma
            d_gamma_after_activation_d_gamma = (1.0-gamma_after_activation) * gamma_after_activation
            dL_dgamma = dL_dgamma_after_activation * d_gamma_after_activation_d_gamma

            #2.3.5 Update the gradient of gamma
            ti.atomic_add(grad_Ellipsoid_features[related_index,8], dL_dgamma)

            #2.4 Get the gradient of positions from the prospective of gaussian_exp
            #2.4.1 Get the gradient of gaussian_exp
            dL_dgaussian_exp = dL_dGamma * (gamma_after_activation * wavelength) + dL_dAlpha * alpha_after_activation

            #2.4.2 Get the gradient of xy_2D
            dL_dxy_2D = dL_dgaussian_exp * d_exp_d_xy_2D    

            magnitude_grad_xy2D = tm.sqrt(dL_dxy_2D[0]**2 + dL_dxy_2D[1]**2)

            ti.atomic_add(magnitude_grad_uv[related_index], magnitude_grad_xy2D)

            #2.4.3 Get the gradient of position3D
            
            d_xy_2D_d_pos_3D = project_Rotation_jacobian(normal_vector = nv_Tx)
            dL_dpos_3D = dL_dxy_2D @ d_xy_2D_d_pos_3D
            for k in ti.static(range(3)):
                ti.atomic_add(grad_Ellipsoid_position[related_index,k], dL_dpos_3D[k])
            
            #2.5 Get the gradient of q,s from the prospective of gaussian_exp
            #2.5.1 Get the gradient of cov_2D
            dL_dcov_2D_unflated = dL_dgaussian_exp * d_exp_d_cov_2D
            dL_dcov_2D = tm.vec4(dL_dcov_2D_unflated[0,0],
                                dL_dcov_2D_unflated[0,1],
                                dL_dcov_2D_unflated[1,0],
                                dL_dcov_2D_unflated[1,1]) #flatten

            cov_rotation=tm.vec4([Ellipsoid_features[related_index, 0],Ellipsoid_features[related_index, 1],\
                Ellipsoid_features[related_index, 2],Ellipsoid_features[related_index, 3]])

            cov_scale=tm.vec3([Ellipsoid_features[related_index, 4],Ellipsoid_features[related_index, 5],\
                                Ellipsoid_features[related_index, 6]])
            #2.5.2 Get the gradient of q, s
            d_cov_2D_d_q, d_cov_2D_d_s=project_covariance_jacobian(
                                        direct=nv_Tx,
                                        cov_rotation=cov_rotation,
                                        cov_scale=cov_scale,)
            dL_dq = dL_dcov_2D @ d_cov_2D_d_q
            dL_ds = dL_dcov_2D @ d_cov_2D_d_s

            for k in ti.static(range(4)):
                ti.atomic_add(grad_Ellipsoid_features[related_index, k], dL_dq[k])

            for k in ti.static(range(3)):
                ti.atomic_add(grad_Ellipsoid_features[related_index, k+4], dL_ds[k])

        #7.7 Get the backward of Free_Space_Tx
        if num_related_Ellipsoids_Tx > 0:

            key_Tx_min = Encoded_key_Tx[target_end_idx_Tx - 1 ] ####
            min_distance_Tx_scaled = ti.cast( (key_Tx_min >> 24) & ti.u64(0xFFFF), ti.f32)
            min_distance_Tx = min_distance_Tx_scaled / depth_to_sort_key_scale

            min_related_idx_Tx = ti.cast( key_Tx_min & ti.u64(0xFFFFFF), ti.i32)

            min_related_index_Tx = point_id_in_range[min_related_idx_Tx]

            Free_space_Tx = tm.vec2(wavelength/(4*tm.pi*min_distance_Tx + eps1)*tm.cos(-2 * tm.pi * min_distance_Tx / wavelength), 
                            wavelength/(4*tm.pi*min_distance_Tx + eps1)*tm.sin(-2 * tm.pi * min_distance_Tx / wavelength))

            dSBH_input_dFree_space_Tx = tm.cdiv(SBH_input_temp, Free_space_Tx)
            dSBH_input_dFree_space_Tx_conj = tm.vec2(dSBH_input_dFree_space_Tx[0], -dSBH_input_dFree_space_Tx[1])

            dL_dFree_space_Tx = tm.cmul(dL_dSBH_input, dSBH_input_dFree_space_Tx_conj)

            dFree_Space_Tx_dR = -wavelength/(4*tm.pi*min_distance_Tx**2 + eps1) * tm.vec2(tm.cos(-2 * tm.pi * min_distance_Tx / wavelength), tm.sin(-2 * tm.pi * min_distance_Tx / wavelength))+\
                                wavelength/(4*tm.pi*min_distance_Tx + eps1) *\
                                tm.cmul(tm.vec2(tm.cos(-2 * tm.pi * min_distance_Tx / wavelength), tm.sin(-2 * tm.pi * min_distance_Tx / wavelength)),
                                        tm.vec2(0.0, -2 * tm.pi / wavelength))
            
            dFree_Space_Tx_dR_conj = tm.vec2(dFree_Space_Tx_dR[0], -dFree_Space_Tx_dR[1])

            #7.7.1 Get the gradient of min_Distance
            scatter_constant = tm.sqrt(4*tm.pi) / wavelength
            dL_dR = 2.0 * tm.cmul(dL_dFree_space_Tx, dFree_Space_Tx_dR_conj)[0] * scatter_constant  #R is equal to z after rotation

            #7.7.2 Get the gradient of position
            
            T = get_rotation_matrix(nv_Tx)
            dR_dposition = tm.vec3(T[2,0], T[2,1], T[2,2])
            dL_dposition_Fs_Tx = dL_dR * dR_dposition

            #7.7.3 Update the gradient of position from the prospective of Free Space

            for k in ti.static(range(3)):
                ti.atomic_add(grad_Ellipsoid_position[min_related_index_Tx,k], dL_dposition_Fs_Tx[k])
                    
@ti.kernel
def gaussian_backward_LOS(
                            Ellipsoid_position: ti.types.ndarray(ti.f32, ndim=2),  #（N,3）
                            Ellipsoid_features: ti.types.ndarray(ti.f32, ndim=2),  #feature （N,282）
                            filtered_point_id_in_range_phi: ti.types.ndarray(ti.i32, ndim=1),  # （M,）
                            normal_vector:ti.types.ndarray(ti.f32, ndim=1),  # (1,3)
                            Target_grad_3D_position:ti.types.ndarray(ti.f32, ndim=2),
                            csi:ti.types.ndarray(ti.f32, ndim=2),  # (1, 2) 
                            LOS_Free_space_record:ti.types.ndarray(ti.f32, ndim=2),  # (1,)
                            grad_CSI:ti.types.ndarray(ti.f32, ndim=2),  # (Num_of_Antennas, 2)
                            grad_Ellipsoid_position:ti.types.ndarray(ti.f32, ndim=2),  # (N, 3)
                            grad_Ellipsoid_features:ti.types.ndarray(ti.f32, ndim=2),  # (N, X)
                            magnitude_grad_uv:ti.types.ndarray(ti.f32, ndim=1),  # (N,)
                            Tx_position:ti.types.ndarray(ti.f32, ndim=1),  # (1,3)
                            Rx_position:ti.types.ndarray(ti.f32, ndim=1),  # (1,3)
                            wavelength:ti.f32,
                            Rx_row: ti.i32,
                            Rx_col: ti.i32,
                            vertical_spacing: ti.f32,
                            horizontal_spacing: ti.f32
                                        ):  # 

    dL_dCSI = mat16x2f([
    [grad_CSI[0,0], grad_CSI[0,1]],
    [grad_CSI[1,0], grad_CSI[1,1]],
    [grad_CSI[2,0], grad_CSI[2,1]],
    [grad_CSI[3,0], grad_CSI[3,1]],
    [grad_CSI[4,0], grad_CSI[4,1]],
    [grad_CSI[5,0], grad_CSI[5,1]],
    [grad_CSI[6,0], grad_CSI[6,1]],
    [grad_CSI[7,0], grad_CSI[7,1]],
    [grad_CSI[8,0], grad_CSI[8,1]],
    [grad_CSI[9,0], grad_CSI[9,1]],
    [grad_CSI[10,0], grad_CSI[10,1]],
    [grad_CSI[11,0], grad_CSI[11,1]],
    [grad_CSI[12,0], grad_CSI[12,1]],
    [grad_CSI[13,0], grad_CSI[13,1]],
    [grad_CSI[14,0], grad_CSI[14,1]],
    [grad_CSI[15,0], grad_CSI[15,1]]
        ])
    
    eps = 1e-10
    eps1 = 1e-6

    total_num_of_target_Ellipsoids = filtered_point_id_in_range_phi.shape[0] #num_elements

    nv = tm.vec3(normal_vector[0], normal_vector[1], normal_vector[2])

    theta = tm.acos(nv[2])
    phi = tm.atan2(nv[1], nv[0])
    csi_idx = tm.vec2(csi[0,0], csi[0,1])

    Ant_Tx = tm.vec3(Tx_position[0], Tx_position[1], Tx_position[2])
    Ant_Rx = tm.vec3(Rx_position[0], Rx_position[1], Rx_position[2])

    steering_vector_conj = get_steering_vector_conj(  row=Rx_row, 
                                                col=Rx_col, 
                                                theta=theta,
                                                phi=phi,
                                                wavelength=wavelength, 
                                                vertical_spacing=vertical_spacing, 
                                                horizontal_spacing=horizontal_spacing
                                )
    
    dL_dcsi = tm.vec2(0.0, 0.0)
    # get the gradient of csi
    for k in ti.ndrange(16):
        dL_dcsi[0] += 2.0*tm.cmul(dL_dCSI[k,:], steering_vector_conj[k,:])[0]
        dL_dcsi[1] += 2.0*tm.cmul(dL_dCSI[k,:], steering_vector_conj[k,:])[1]


    Distance_Tx_Rx = Distance3D(Ant_Tx, Ant_Rx, nv)

    for related_idx in ti.ndrange(total_num_of_target_Ellipsoids):

        related_index = filtered_point_id_in_range_phi[related_idx]

        #From Distance perspective, filtering
        #####
        #2.1 Initialize the mask
        mask_distance_Rx = ti.int8(0)
        mask_projection_Rx = ti.int8(0)

        #2.2 From distance's perspective, filtering
        xyz_3D_related = tm.vec3(Ellipsoid_position[related_index,0], 
                            Ellipsoid_position[related_index,1], Ellipsoid_position[related_index,2])
    
        Related_Distance_Rx = Distance3D(xyz_3D_related, Ant_Rx, nv)

        if Related_Distance_Rx > 0 and ( ti.abs (Related_Distance_Rx - Distance_Tx_Rx) <= eps1 or Related_Distance_Rx < Distance_Tx_Rx): 
            mask_distance_Rx = ti.int8(1)

        if mask_distance_Rx == 0:
            continue
    
        #2.3 Rx_side_projection

        #2.3.1 From features get Cov_matrices of all relevant Ellipsoids.
        q_Rx = tm.vec4([Ellipsoid_features[related_index, offset] for offset in ti.static(range(4))])
        q_Rx = q_Rx/q_Rx.norm()  # Activation of quaternion
        s_Rx = tm.vec3([Ellipsoid_features[related_index, offset] for offset in ti.static(range(4,7))])
        s_Rx = tm.exp(s_Rx)     # Activation of scale

        R_Rx = rotation_matrix_from_quaternion(q_Rx)
        S_Rx = Scale_matrix_from_scale_feature(s_Rx)
        Cov_3D_Rx = R_Rx @ S_Rx @ S_Rx.transpose() @ R_Rx.transpose()

        #2. Rotate and projection, get 2D positions and features
    
        xy_2D_Rx, Cov_2D_Rx,_ = Projection_2D(xyz_3D_related, Cov_3D_Rx, Ant_Rx, nv)

        #4. get the radius of the 2D Ellipsoids
        lamdbda = (Cov_2D_Rx[0, 0] + Cov_2D_Rx[1, 1] +
                            ti.sqrt((Cov_2D_Rx[0, 0] - Cov_2D_Rx[1, 1]) * (Cov_2D_Rx[0, 0] - Cov_2D_Rx[1, 1]) + 4.0 * Cov_2D_Rx[0, 1] * Cov_2D_Rx[1, 0])) / 2.0
        radius2D_LOS = 3.0 * ti.sqrt(lamdbda)

        #2.3.4 Filtering according to the radius
        if ti.abs(xy_2D_Rx[0]) < radius2D_LOS and ti.abs(xy_2D_Rx[1]) < radius2D_LOS:
            mask_projection_Rx = ti.int8(1)

        ######

        ######
        #2.4 Start rendering for Valid_related_Ellipsoids

        if mask_distance_Rx == 1 and mask_projection_Rx == 1:

            #2.4.1 Get properties of related_Ellipsoid
            inv_cov_rescale = get_point_conic_and_rescale(Cov_2D_Rx)

            Ellipsoid_exp, d_exp_d_xy_2D, d_exp_d_cov_2D = grad_exp_from_conic_and_rescale(
                    xy_2D=xy_2D_Rx,
                    conic_and_rescale=inv_cov_rescale,
                )


            alpha_after_activation = Sigmoid(Ellipsoid_features[related_index,7])
            gamma_after_activation = Sigmoid(Ellipsoid_features[related_index,8])

            Alpha = alpha_after_activation * Ellipsoid_exp
            Gamma = gamma_after_activation * wavelength * Ellipsoid_exp

            Alpha = ti.min(Alpha, 0.99)

            dcsi_dAlpha_conj = tm.vec2(-csi_idx[0] / (1.0 - Alpha), csi_idx[1] / (1.0 - Alpha))

            dL_dAlpha = 2.0 * tm.cmul(dL_dcsi,dcsi_dAlpha_conj)[0]

            #2.2.2 Get the gradient of alpha after activation
            d_Alpha_d_alpha_after_activation = Ellipsoid_exp 
            dL_dalpha_after_activation = dL_dAlpha * d_Alpha_d_alpha_after_activation

            #2.2.3 Get the gradient of alpha
            d_alpha_after_activation_d_alpha = (1.0-alpha_after_activation) * alpha_after_activation
            #2.2.4 Update the gradient of alpha
            dL_dalpha = dL_dalpha_after_activation * d_alpha_after_activation_d_alpha
            ti.atomic_add(grad_Ellipsoid_features[related_index,7], dL_dalpha)

            #2.3 Get the gradient of gamma
            #2.3.1 Get the gradient of Gamma_exp
            phase_shift = tm.vec2(tm.cos(-2 * tm.pi * Gamma / wavelength), tm.sin(-2 * tm.pi * Gamma / wavelength))

            dcsi_dexp_Gamma = tm.cdiv(csi_idx, phase_shift)
            dcsi_dexp_Gamma_conj = tm.vec2(dcsi_dexp_Gamma[0], -dcsi_dexp_Gamma[1])
            dL_dexp_Gamma = tm.cmul(dL_dcsi, dcsi_dexp_Gamma_conj)

            #2.3.2 Get the gradient of Gamma
            dexp_Gamma_dGamma_temp = tm.vec2(0.0, -2 * tm.pi / wavelength)
            dexp_Gamma_dGamma = tm.cmul(dexp_Gamma_dGamma_temp, phase_shift)
            dexp_Gamma_dGamma_conj = tm.vec2(dexp_Gamma_dGamma[0], -dexp_Gamma_dGamma[1])
            dL_dGamma = 2.0 * tm.cmul(dL_dexp_Gamma, dexp_Gamma_dGamma_conj)[0]

            #2.3.3 Get the gradient of gamma after activation
            d_Gamma_d_gamma_after_activation = Ellipsoid_exp * wavelength
            dL_dgamma_after_activation = dL_dGamma * d_Gamma_d_gamma_after_activation

            #2.3.4 Get the gradient of gamma
            d_gamma_after_activation_d_gamma = (1.0-gamma_after_activation) * gamma_after_activation
            dL_dgamma = dL_dgamma_after_activation * d_gamma_after_activation_d_gamma

            #2.3.5 Update the gradient of gamma
            ti.atomic_add(grad_Ellipsoid_features[related_index,8], dL_dgamma)

            #2.4 Get the gradient of positions from the prospective of gaussian_exp
            #2.4.1 Get the gradient of gaussian_exp
            dL_dgaussian_exp = dL_dGamma * (gamma_after_activation * wavelength) + dL_dAlpha * alpha_after_activation

            #2.4.2 Get the gradient of xy_2D
            dL_dxy_2D = dL_dgaussian_exp * d_exp_d_xy_2D

            magnitude_grad_xy2D = tm.sqrt(dL_dxy_2D[0]**2 + dL_dxy_2D[1]**2)

            ti.atomic_add(magnitude_grad_uv[related_index], magnitude_grad_xy2D)

            #2.4.3 Get the gradient of position3D
            d_xy_2D_d_pos_3D = project_Rotation_jacobian(normal_vector = nv)
            dL_dpos_3D = dL_dxy_2D @ d_xy_2D_d_pos_3D
            for k in ti.static(range(3)):
                ti.atomic_add(grad_Ellipsoid_position[related_index,k], dL_dpos_3D[k])
                ti.atomic_add(Target_grad_3D_position[related_index,k], dL_dpos_3D[k])
            
            #2.5 Get the gradient of q,s from the prospective of gaussian_exp
            #2.5.1 Get the gradient of cov_2D
            dL_dcov_2D_unflated = dL_dgaussian_exp * d_exp_d_cov_2D
            dL_dcov_2D = tm.vec4(dL_dcov_2D_unflated[0,0],
                                    dL_dcov_2D_unflated[0,1],
                                    dL_dcov_2D_unflated[1,0],
                                    dL_dcov_2D_unflated[1,1]) #flatten

            cov_rotation=tm.vec4([Ellipsoid_features[related_index, 0],Ellipsoid_features[related_index, 1],\
                Ellipsoid_features[related_index, 2],Ellipsoid_features[related_index, 3]])
        
            cov_scale=tm.vec3([Ellipsoid_features[related_index, 4],Ellipsoid_features[related_index, 5],\
                                Ellipsoid_features[related_index, 6]])
            #2.5.2 Get the gradient of q, s
            d_cov_2D_d_q, d_cov_2D_d_s=project_covariance_jacobian(
                                        direct=nv,
                                        cov_rotation=cov_rotation,
                                        cov_scale=cov_scale,)
            dL_dq = dL_dcov_2D @ d_cov_2D_d_q
            dL_ds = dL_dcov_2D @ d_cov_2D_d_s

            for k in ti.static(range(4)):
                ti.atomic_add(grad_Ellipsoid_features[related_index, k], dL_dq[k])
        
            for k in ti.static(range(3)):
                ti.atomic_add(grad_Ellipsoid_features[related_index, k+4], dL_ds[k])

class GaussianPointCloudRasterisation(torch.nn.Module):
    @dataclass
    class GaussianPointCloudRasterisationConfig(YAMLWizard):
        Rx_row : int = 5
        Rx_col: int = 5
        vertical_spacing: float = 0.5
        horizontal_spacing: float = 0.5
        depth_to_sort_key_scale: float = 1e4
        grad_SBH_factor: float = 5.
        grad_high_order_SBH_factor: float = 0.25
        grad_high_order_SBH_factor_Im: float = 0.25
        grad_s_factor: float = 0.5
        grad_q_factor: float = 2.
        grad_alpha_factor: float = 20.
        grad_gamma_factor: float = 20.
        grad_coeffient: float = 1.

    @dataclass
    class Gaussian_Ellipsoid_Input:
        Ellipsoid_position: torch.Tensor  # Nx3
        Ellipsoid_features: torch.Tensor  # Nx282(4+3+1+136*2+2)
        point_invalid_mask: torch.Tensor  # N
        deg: int # 1
        Rx_position: torch.Tensor  # 3
        Tx_position: torch.Tensor  # 3
        #Los_info: torch.Tensor  # 1
        frequency: float  # 1
        #point_invalid_mask: torch.Tensor  # N
        max_sh_band: int = 3
        LOS: bool = False
        

    @dataclass
    class BackwardValidPointHookInput:
        point_id_in_range: torch.Tensor  # M
        point_id_in_range_csi: torch.Tensor  # M
        num_related_Ellipsoids: torch.Tensor
        grad_Ellipsoid_position: torch.Tensor  # M,3
        grad_Ellipsoid_features: torch.Tensor  # M,282
        magnitude_grad_uv: torch.Tensor  # M


    def __init__(
        self,
        config: GaussianPointCloudRasterisationConfig,
        backward_valid_point_hook: Optional[Callable[[BackwardValidPointHookInput], None]] = None,
    ):
        super().__init__()
        self.config = config
        self.Rx_row = self.config.Rx_row
        self.Rx_col = self.config.Rx_col
        self.vertical_spacing = self.config.vertical_spacing
        self.horizontal_spacing = self.config.horizontal_spacing
        self.backward_valid_input = None
        self.grad_result = None

        class _module_function(torch.autograd.Function):

            @staticmethod
            def forward(ctx,
                        Ellipsoid_position,
                        Ellipsoid_features,
                        point_invalid_mask,
                        Rx_position,
                        Tx_position,
                        deg,
                        frequency,
                        max_sh_band,
                        LOS
                        ):    
            

                # Step 0: Filtering according to the point_invalid_mask
                
                wavelength = c / frequency

                point_id = torch.arange(Ellipsoid_position.shape[0], dtype=torch.int32, device=Ellipsoid_position.device)

                point_id_in_range = point_id[point_invalid_mask == 0].contiguous()

                del point_id
                num_elements = point_id_in_range.shape[0]

                #Step 1: Set the maximun value of position(determined by the boundry of scenarios of interest)

                # # # ##### Conference room dataset
                # Ellipsoid_position[:,0] = torch.clamp(Ellipsoid_position[:,0], min=-1.5, max=1.5)
                # Ellipsoid_position[:,1] = torch.clamp(Ellipsoid_position[:,1], min=-1.5, max=1.5)
                # Ellipsoid_position[:,2] = torch.clamp(Ellipsoid_position[:,2], min=0.0, max=2.5)

                ### Bedroom dataset
                Ellipsoid_position[:,0] = torch.clamp(Ellipsoid_position[:,0], min=-2.4, max=2.4)
                Ellipsoid_position[:,1] = torch.clamp(Ellipsoid_position[:,1], min=-2.4, max=2.4)
                Ellipsoid_position[:,2] = torch.clamp(Ellipsoid_position[:,2], min=0.0, max=3.0)

                ## Office dataset
                # Ellipsoid_position[:,0] = torch.clamp(Ellipsoid_position[:,0], min=0.0, max=5.0)
                # Ellipsoid_position[:,1] = torch.clamp(Ellipsoid_position[:,1], min=0.0, max=8.0)
                # Ellipsoid_position[:,2] = torch.clamp(Ellipsoid_position[:,2], min=0.0, max=3.2)

                ##Recording for adaptive control
                num_related_Ellipsoids = torch.zeros((Ellipsoid_position.shape[0],),dtype=torch.int32,device=Ellipsoid_position.device)

                # 1.1 Tx side: still the num_of_elements
                normal_vector_Tx = torch.zeros((num_elements, 3), dtype=torch.float32, device=Ellipsoid_position.device)
                normal_vector_Tx[:,:] = Ellipsoid_position[(point_invalid_mask == 0),:] - Tx_position[0:3]
                normal_vector_Tx = normal_vector_Tx/normal_vector_Tx.norm(dim=1).reshape(-1,1)

                #1.2 Rx side: the num_of_pixels for planB

                normal_vector_Rx = torch.zeros((num_elements, 3), dtype=torch.float32, device=Ellipsoid_position.device)
                normal_vector_Rx[:,:] = Ellipsoid_position[(point_invalid_mask == 0),:] - Rx_position[0:3]  
                normal_vector_Rx = normal_vector_Rx/normal_vector_Rx.norm(dim=1).reshape(-1,1) # Normalize the normal vectors


                # Rx: now the num_of_pixels
                num_pixels = 180 * 180

                #step1: Get the normal_vector_Rx
                normal_vector_pixels = get_normal_vector_Rx(num_pixels)        # azimuth[0,1,..0,1..], elevation [0,0,..1,1..]

                phi = torch.atan2(normal_vector_Rx[:,1],normal_vector_Rx[:,0]).reshape(-1,1)

                normal_vector_Tx = normal_vector_Tx.contiguous()
                normal_vector_Rx = normal_vector_Rx.contiguous()
                phi = phi.contiguous()

                mask_csi = (phi <= 0.5 * torch.pi) & (phi >= -0.5 * torch.pi)

                filtered_point_id_in_range_phi = point_id_in_range[mask_csi.squeeze()]  # points needs SBH

                filtered_normal_vector_Tx = normal_vector_Tx[mask_csi.squeeze(),:]

                filtered_normal_vector_Rx = normal_vector_Rx[mask_csi.squeeze(),:]

                del normal_vector_Tx, normal_vector_Rx, mask_csi

                #Step 2: Caluculating the nums first, save the space of GPU

                num_key_Tx = torch.zeros((filtered_point_id_in_range_phi.shape[0],), dtype=torch.int32, device=Ellipsoid_position.device)
                num_key_Rx = torch.zeros((num_pixels,), dtype=torch.int32, device=Ellipsoid_position.device)

                total_count = torch.zeros((2,), dtype=torch.int64, device=Ellipsoid_position.device)
                Valid_Ellipsoid_count(                
                    point_id_in_range=point_id_in_range,
                    filtered_point_id_in_range_phi=filtered_point_id_in_range_phi,
                    Tx_position=Tx_position,
                    Rx_position=Rx_position,
                    Ellipsoid_position=Ellipsoid_position,
                    Ellipsoid_features=Ellipsoid_features,
                    num_key_Tx=num_key_Tx,
                    num_key_Rx=num_key_Rx,
                    filtered_normal_vector_Tx=filtered_normal_vector_Tx,
                    normal_vector_pixels=normal_vector_pixels,
                    total_count=total_count,
                )

                #Step 3: Get keys of pixels-Ellipsoids

                print("\ntotal_count_check",total_count)

                Encoded_key_Tx = torch.zeros( ( total_count[0], ), dtype=torch.int64, device=Ellipsoid_position.device)
                Encoded_key_Rx = torch.zeros( ( total_count[1], ), dtype=torch.int64, device=Ellipsoid_position.device)
                csi_backward_buffer = torch.zeros( (total_count[1], 2), dtype=torch.float32, device=Ellipsoid_position.device)

                if total_count[1] == 0: ## No valid rendering point, maybe the dataset issue or para issue, return directly however.
                    CSI = torch.full((self.Rx_col * self.Rx_row,), 1e-10 + 1e-10j, dtype=torch.complex64, device=Ellipsoid_position.device)
                    
                    Encoded_key_Tx = Encoded_key_Rx  = start_end_idx_Rx = start_end_idx_Tx = normal_vector = LOS_Free_space_record = filtered_normal_vector_Tx =\
                    filtered_normal_vector_Rx = normal_vector_pixels = csi_without_steering_LOS = csi_without_steering = num_related_Ellipsoids =\
                    accumulated_CSI_for_target_Ellipsoids = SBH_input = None
                    ctx.save_for_backward(
                        Ellipsoid_position,
                        Ellipsoid_features,
                        point_invalid_mask,
                        point_id_in_range,
                        filtered_point_id_in_range_phi,
                        csi_backward_buffer,
                        Encoded_key_Tx,
                        Encoded_key_Rx,
                        start_end_idx_Tx,
                        start_end_idx_Rx,
                        Tx_position,
                        Rx_position,
                        normal_vector,
                        LOS_Free_space_record,
                        filtered_normal_vector_Tx,
                        filtered_normal_vector_Rx,
                        normal_vector_pixels,
                        csi_without_steering_LOS,
                        csi_without_steering,
                        num_related_Ellipsoids,
                        accumulated_CSI_for_target_Ellipsoids,
                        SBH_input,

                    )
                    ctx.max_sh_band = max_sh_band
                    ctx.deg = deg
                    ctx.wavelength = wavelength
                    ctx.LOS = LOS

                    torch.cuda.empty_cache()

                    return CSI

                #Step 3.1： Get keys
                if Encoded_key_Tx.shape[0] > 0 or Encoded_key_Rx.shape[0] > 0:
                    Get_keys(  
                        Encoded_key_Tx=Encoded_key_Tx,
                        Encoded_key_Rx=Encoded_key_Rx,              
                        point_id_in_range=point_id_in_range,
                        filtered_point_id_in_range_phi=filtered_point_id_in_range_phi,
                        Tx_position=Tx_position,
                        Rx_position=Rx_position,
                        Ellipsoid_position=Ellipsoid_position,
                        Ellipsoid_features=Ellipsoid_features,
                        num_key_Tx=num_key_Tx,
                        num_key_Rx=num_key_Rx,
                        filtered_normal_vector_Tx=filtered_normal_vector_Tx,
                        normal_vector_pixels=normal_vector_pixels,
                        depth_to_sort_key_scale=self.config.depth_to_sort_key_scale,
                        wavelength=wavelength,
                    )

                del num_key_Tx, num_key_Rx, total_count
                torch.cuda.empty_cache()
                #Step 4: properly sorted according to the distance and get the order  

                #Step 4.1: sort the Tx key

                #Tx coding: 24-bits target_idx + 16-bits distance + 24-bits related_idx                  
                Encoded_key_Tx, _ = Encoded_key_Tx.sort()

                #Rx coding: 16-bits pixel_idx + 16-bits distance + 32-bits target_idx
                Encoded_key_Rx, _ = Encoded_key_Rx.sort()



                #Step 5: Find the start and end index every target index
                start_end_idx_Tx = torch.zeros((filtered_point_id_in_range_phi.shape[0],2), dtype=torch.int32, device=Ellipsoid_position.device)

                start_end_idx_Rx = torch.zeros((num_pixels,2), dtype=torch.int32, device=Ellipsoid_position.device)

                if Encoded_key_Tx.shape[0] > 0 or Encoded_key_Rx.shape[0] > 0:
                    find_related_start_end_end_idx(
                        Encoded_key_Tx=Encoded_key_Tx,
                        Encoded_key_Rx=Encoded_key_Rx,
                        start_end_idx_Tx=start_end_idx_Tx,
                        start_end_idx_Rx=start_end_idx_Rx,
                    )



                #Step 6: Start Rendering

                SBH_input = torch.zeros((filtered_point_id_in_range_phi.shape[0], 2), dtype=torch.float32, device=Ellipsoid_position.device)

                total_csi = torch.zeros([self.Rx_col*self.Rx_row, 2], dtype=torch.float32, device=Ellipsoid_position.device)
                csi_without_steering = torch.zeros([num_pixels, 2], dtype=torch.float32, device=Ellipsoid_position.device)

                accumulated_CSI_for_target_Ellipsoids = torch.zeros((filtered_point_id_in_range_phi.shape[0], self.Rx_col*self.Rx_row , 2), dtype=torch.float32, device=Ellipsoid_position.device)
                
                Wireless_Rendering( 
                    point_id_in_range=point_id_in_range,               
                    filtered_point_id_in_range_phi=filtered_point_id_in_range_phi,
                    Tx_position=Tx_position,
                    Rx_position=Rx_position,
                    Ellipsoid_position=Ellipsoid_position,
                    Ellipsoid_features=Ellipsoid_features,
                    filtered_normal_vector_Tx=filtered_normal_vector_Tx,
                    filtered_normal_vector_Rx=filtered_normal_vector_Rx,
                    normal_vector_pixels=normal_vector_pixels,
                    num_related_Ellipsoids=num_related_Ellipsoids,
                    deg=deg,
                    wavelength=wavelength,
                    depth_to_sort_key_scale=self.config.depth_to_sort_key_scale,
                    Encoded_key_Tx=Encoded_key_Tx,
                    Encoded_key_Rx=Encoded_key_Rx,
                    start_end_idx_Tx=start_end_idx_Tx,
                    start_end_idx_Rx=start_end_idx_Rx,
                    total_csi=total_csi,
                    csi_without_steering=csi_without_steering,
                    SBH_input=SBH_input,
                    csi_backward_buffer=csi_backward_buffer,
                    accumulated_CSI_for_target_Ellipsoids=accumulated_CSI_for_target_Ellipsoids,
                    Rx_row=self.Rx_row,
                    Rx_col=self.Rx_col,
                    vertical_spacing=self.vertical_spacing * wavelength,
                    horizontal_spacing=self.horizontal_spacing * wavelength,
                )
                
                ##accumulated_CSI_for_target_Ellipsoids_sum = torch.sum(accumulated_CSI_for_target_Ellipsoids, dim = 0)


                real_part = total_csi[:,0]
                image_part = total_csi[:,1]

                CSI = torch.complex(real_part, image_part)


                nonzero_elements1 = torch.nonzero(CSI)
                nonzero_count1 = nonzero_elements1.size(0)
                #print("nonzero_count1:",nonzero_count1)
                if nonzero_count1 == 0:
                    print(" CSI all zero")
                    exit()


                del real_part, image_part, total_csi

                LOS_Free_space_record = Distance_LOS = normal_vector = csi_without_steering_LOS= None

                if LOS == 1: #possible LOS


                    normal_vector = Tx_position - Rx_position
                    normal_vector = normal_vector/torch.norm(normal_vector)
                    total_csi_LOS = torch.zeros([self.Rx_col*self.Rx_row, 2], dtype=torch.float32, device=Ellipsoid_position.device)
                    csi_without_steering_LOS = torch.zeros([1, 2], dtype=torch.float32, device=Ellipsoid_position.device)
                    
                    Distance_LOS = torch.zeros((filtered_point_id_in_range_phi.shape[0],), dtype=torch.float32, device=Ellipsoid_position.device)

                    LOS_Free_space_record = torch.zeros((2,2), dtype=torch.float32, device=Ellipsoid_position.device)

                    LOS_start_time = time.time()
                    Wireless_Rendering_LOS(
                        Distance_LOS=Distance_LOS,
                        LOS_Free_space_record=LOS_Free_space_record,
                        filtered_point_id_in_range_phi=filtered_point_id_in_range_phi,
                        Tx_position=Tx_position,
                        Rx_position=Rx_position,
                        Ellipsoid_position=Ellipsoid_position,
                        Ellipsoid_features=Ellipsoid_features,
                        normal_vector=normal_vector,
                        num_related_Ellipsoids=num_related_Ellipsoids,
                        wavelength = wavelength,
                        total_csi_LOS=total_csi_LOS,
                        csi_without_steering_LOS=csi_without_steering_LOS,
                        Rx_row = self.Rx_row,
                        Rx_col = self.Rx_col,
                        vertical_spacing = self.vertical_spacing * wavelength,
                        horizontal_spacing = self.horizontal_spacing * wavelength,
                        )
                    LOS_end_time = time.time()
                    
                    real_part_LOS = total_csi_LOS[:,0]
                    image_part_LOS = total_csi_LOS[:,1]

                    CSI_LOS = torch.complex(real_part_LOS, image_part_LOS)
                    

                    CSI += CSI_LOS

                    del real_part_LOS, image_part_LOS, total_csi_LOS

                    del Distance_LOS


                ctx.save_for_backward(
                    Ellipsoid_position,
                    Ellipsoid_features,
                    point_invalid_mask,
                    point_id_in_range,
                    filtered_point_id_in_range_phi,
                    csi_backward_buffer,
                    Encoded_key_Tx,
                    Encoded_key_Rx,
                    start_end_idx_Tx,
                    start_end_idx_Rx,
                    Tx_position,
                    Rx_position,
                    normal_vector,
                    LOS_Free_space_record,
                    filtered_normal_vector_Tx,
                    filtered_normal_vector_Rx,
                    normal_vector_pixels,
                    csi_without_steering_LOS,
                    csi_without_steering,
                    num_related_Ellipsoids,
                    accumulated_CSI_for_target_Ellipsoids,
                    SBH_input,

                )
                ctx.max_sh_band = max_sh_band
                ctx.deg = deg
                ctx.wavelength = wavelength
                ctx.LOS = LOS

                torch.cuda.empty_cache()

                return CSI

            @staticmethod
            def backward(ctx, grad_CSI_pred):
                grad_Ellipsoid_position = grad_Ellipsoid_features = None

                if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
                    Ellipsoid_position,\
                    Ellipsoid_features,\
                    point_invalid_mask,\
                    point_id_in_range,\
                    filtered_point_id_in_range_phi,\
                    csi_backward_buffer,\
                    Encoded_key_Tx,\
                    Encoded_key_Rx,\
                    start_end_idx_Tx,\
                    start_end_idx_Rx,\
                    Tx_position,\
                    Rx_position,\
                    normal_vector,\
                    LOS_Free_space_record,\
                    filtered_normal_vector_Tx,\
                    filtered_normal_vector_Rx,\
                    normal_vector_pixels,\
                    csi_without_steering_LOS,\
                    csi_without_steering,\
                    num_related_Ellipsoids,\
                    accumulated_CSI_for_target_Ellipsoids,\
                    SBH_input= ctx.saved_tensors
                    
                    deg = ctx.deg
                    wavelength = ctx.wavelength
                    max_sh_band = ctx.max_sh_band
                    LOS = ctx.LOS

                    grad_CSI = torch.zeros((self.Rx_row*self.Rx_col, 2), dtype=torch.float32, device='cuda')
                    grad_Ellipsoid_position = torch.zeros_like(Ellipsoid_position,dtype=torch.float32,device=Ellipsoid_position.device)          #(N,3)
                    grad_Ellipsoid_features = torch.zeros_like(Ellipsoid_features,dtype=torch.float32,device=Ellipsoid_position.device) #(N,282 )

                    if Encoded_key_Tx is None or Encoded_key_Rx is None:
                        return grad_Ellipsoid_position, \
                                grad_Ellipsoid_features, \
                                None, \
                                None, \
                                None, \
                                None, \
                                None, \
                                None, \
                                None, \
                                None, \
                                None

                    
                    grad_CSI = torch.cat([grad_CSI_pred.real.unsqueeze(1), grad_CSI_pred.imag.unsqueeze(1)], dim=1)
                    
                    #print("pred_grad",2*grad_Spectrum.to(torch.complex64).reshape(1,-1)@self.grad_result_test,"true_grad",grad_CSI_pred[0])


                    grad_CSI = grad_CSI.contiguous()


                    magnitude_grad_uv = torch.zeros(size=(Ellipsoid_position.shape[0], ), dtype=torch.float32, device=Ellipsoid_position.device)

                    Target_grad_3D_position = torch.zeros_like(Ellipsoid_position,dtype=torch.float32,device=Ellipsoid_position.device)
                    
                    backward_start_time = time.time()
                    gaussian_backward(
                            Ellipsoid_position=Ellipsoid_position.contiguous(),  # (N, 3)
                            Ellipsoid_features=Ellipsoid_features.contiguous(),  #feature （N，282）
                            point_id_in_range=point_id_in_range.contiguous(),  # N
                            filtered_point_id_in_range_phi=filtered_point_id_in_range_phi.contiguous(),  # N
                            Tx_position=Tx_position.contiguous(),  # (3,)
                            Rx_position=Rx_position.contiguous(),  # (3,)
                            csi=csi_without_steering.contiguous(),  # (N, 2)
                            grad_CSI=grad_CSI.contiguous(),  # (25, 2)
                            csi_backward_buffer=csi_backward_buffer.contiguous(),  # (M, 2)
                            Encoded_key_Tx=Encoded_key_Tx.contiguous(),
                            Encoded_key_Rx=Encoded_key_Rx.contiguous(),
                            start_end_idx_Tx=start_end_idx_Tx.contiguous(),
                            start_end_idx_Rx=start_end_idx_Rx.contiguous(),

                            grad_Ellipsoid_position=grad_Ellipsoid_position.contiguous(),  # (N, 3)
                            grad_Ellipsoid_features=grad_Ellipsoid_features.contiguous(),  # (N, X)
                            magnitude_grad_uv=magnitude_grad_uv.contiguous(),  # (N)
                            filtered_normal_vector_Tx=filtered_normal_vector_Tx.contiguous(),  # (N,3)
                            filtered_normal_vector_Rx=filtered_normal_vector_Rx.contiguous(),  # (N,3)
                            normal_vector_pixels=normal_vector_pixels.contiguous(),  # (num_pixels,3)
                            Target_grad_3D_position = Target_grad_3D_position.contiguous(),
                            accumulated_CSI_for_target_Ellipsoids = accumulated_CSI_for_target_Ellipsoids.contiguous(),  # (M, 16, 2)
                            SBH_input=SBH_input.contiguous(),  # (M, 2)
                            depth_to_sort_key_scale=self.config.depth_to_sort_key_scale,
                            max_sh_band=max_sh_band,
                            deg=deg,
                            wavelength=wavelength,
                            Rx_row = self.Rx_row,
                            Rx_col = self.Rx_col,
                            vertical_spacing = self.vertical_spacing * wavelength,
                            horizontal_spacing = self.horizontal_spacing * wavelength,
                    )
                    backward_end_time = time.time()
                    

                    del filtered_normal_vector_Tx, filtered_normal_vector_Rx,csi_without_steering, Encoded_key_Rx, Encoded_key_Tx, start_end_idx_Rx, start_end_idx_Tx, csi_backward_buffer, SBH_input, accumulated_CSI_for_target_Ellipsoids

                    if LOS == 1 :
                        gaussian_backward_LOS(
                            Ellipsoid_position=Ellipsoid_position.contiguous(),  # (N, 3)
                            Ellipsoid_features=Ellipsoid_features.contiguous(),  #feature （N，282）
                            filtered_point_id_in_range_phi=filtered_point_id_in_range_phi.contiguous(),  # N
                            normal_vector=normal_vector.contiguous(),  # (3,)
                            Target_grad_3D_position = Target_grad_3D_position.contiguous(),
                            csi=csi_without_steering_LOS.contiguous(),  # (1, 2)
                            LOS_Free_space_record=LOS_Free_space_record.contiguous(),  # (2,2)
                            grad_CSI=grad_CSI.contiguous(),  # (25, 2)
                            grad_Ellipsoid_position=grad_Ellipsoid_position.contiguous(),  # (N, 3)
                            grad_Ellipsoid_features=grad_Ellipsoid_features.contiguous(),  # (N, X)
                            magnitude_grad_uv=magnitude_grad_uv.contiguous(),  # (N)
                            Tx_position=Tx_position.contiguous(),  # (3,)
                            Rx_position=Rx_position.contiguous(),  # (3,)
                            wavelength=wavelength,
                            Rx_row = self.Rx_row,
                            Rx_col = self.Rx_col,
                            vertical_spacing = self.vertical_spacing * wavelength,
                            horizontal_spacing = self.horizontal_spacing * wavelength
                        )
                    #grad_Ellipsoid_position[clamp_mask == 1] = 0.0

                    del  normal_vector, csi_without_steering_LOS, LOS_Free_space_record

                    torch.cuda.empty_cache()

                    grad_Ellipsoid_features = self._clear_grad_by_max_sh_band(
                        grad_Ellipsoid_features=grad_Ellipsoid_features,
                        deg=deg)

                    grad_Ellipsoid_features[:,
                                            :4] *= self.config.grad_q_factor

                    
                    grad_Ellipsoid_features[:,
                                            4:7] *= self.config.grad_s_factor

                    grad_Ellipsoid_features[:,
                                            7] *= self.config.grad_alpha_factor



                    grad_Ellipsoid_features[:,8] *= self.config.grad_gamma_factor

                    grad_Ellipsoid_features[:,9] *= self.config.grad_SBH_factor

                    grad_Ellipsoid_features[:,145] *= self.config.grad_SBH_factor

                    # other coefficients are the higher order coefficients of the SH basis
                    grad_Ellipsoid_features[:,10:145] *= self.config.grad_high_order_SBH_factor
                    grad_Ellipsoid_features[:,146:281] *= self.config.grad_high_order_SBH_factor_Im
                    grad_Ellipsoid_features[:,281:282] *= self.config.grad_coeffient
                    
                    self.backward_valid_input = GaussianPointCloudRasterisation.BackwardValidPointHookInput(
                        point_id_in_range=point_id_in_range,
                        point_id_in_range_csi=filtered_point_id_in_range_phi,
                        num_related_Ellipsoids = num_related_Ellipsoids[point_id_in_range],
                        grad_Ellipsoid_position=Target_grad_3D_position[point_id_in_range], 
                        grad_Ellipsoid_features=grad_Ellipsoid_features[point_id_in_range], 
                        magnitude_grad_uv=magnitude_grad_uv[point_id_in_range],
                    )

                    backward_valid_point_hook(self.backward_valid_input)

                return grad_Ellipsoid_position, \
                    grad_Ellipsoid_features, \
                    None, \
                    None, \
                    None, \
                    None, \
                    None, \
                    None, \
                    None, \
                    None, \
                    None

        self._module_function = _module_function

    def _clear_grad_by_max_sh_band(self, grad_Ellipsoid_features: torch.Tensor, deg: int):
        if deg == 0:
            grad_Ellipsoid_features[:, 9 + 1: 9 + 136] = 0.
            grad_Ellipsoid_features[:, 145 + 1: 145 + 136] = 0.

        elif deg == 1:
            #10

            grad_Ellipsoid_features[:, 9+4 : 9+16] = 0.
            grad_Ellipsoid_features[:, 9+19 : 9+31] = 0.
            grad_Ellipsoid_features[:, 9+33 : 9+45] = 0.
            grad_Ellipsoid_features[:, 9+46 : 9+136] = 0.

            grad_Ellipsoid_features[:, 145+4 : 145+16] = 0.
            grad_Ellipsoid_features[:, 145+19 : 145+31] = 0.
            grad_Ellipsoid_features[:, 145+33 : 145+45] = 0.
            grad_Ellipsoid_features[:, 145+46 : 145+136] = 0.

        elif deg == 2:
            #45
            grad_Ellipsoid_features[:, 9+9 : 9+16] = 0.
            grad_Ellipsoid_features[:, 9+24 : 9+31] = 0.
            grad_Ellipsoid_features[:, 9+38 : 9+45] = 0.
            grad_Ellipsoid_features[:, 9+51 : 9+58] = 0.
            grad_Ellipsoid_features[:, 9+63 : 9+70] = 0.
            grad_Ellipsoid_features[:, 9+74 : 9+81] = 0.
            grad_Ellipsoid_features[:, 9+84 : 9+91] = 0.
            grad_Ellipsoid_features[:, 9+93 : 9+100] = 0.
            grad_Ellipsoid_features[:, 9+101 : 9+136] = 0.

            grad_Ellipsoid_features[:, 145+9 : 145+16] = 0.
            grad_Ellipsoid_features[:, 145+24 : 145+31] = 0.
            grad_Ellipsoid_features[:, 145+38 : 145+45] = 0.
            grad_Ellipsoid_features[:, 145+51 : 145+58] = 0.
            grad_Ellipsoid_features[:, 145+63 : 145+70] = 0.
            grad_Ellipsoid_features[:, 145+74 : 145+81] = 0.
            grad_Ellipsoid_features[:, 145+84 : 145+91] = 0.
            grad_Ellipsoid_features[:, 145+93 : 145+100] = 0.
            grad_Ellipsoid_features[:, 145+101 : 145+136] = 0.

        elif deg >= 3:
            pass
        return grad_Ellipsoid_features
    
    def forward(self, input_data: Gaussian_Ellipsoid_Input):
        Ellipsoid_position = input_data.Ellipsoid_position

        Ellipsoid_features = input_data.Ellipsoid_features

        point_invalid_mask = input_data.point_invalid_mask

        Rx_position = input_data.Rx_position

        max_sh_band = input_data.max_sh_band

        Tx_position = input_data.Tx_position 

        deg = input_data.deg

        frequency = input_data.frequency

        LOS = int(input_data.LOS)

        return self._module_function.apply(
            Ellipsoid_position,
            Ellipsoid_features,
            point_invalid_mask,
            Rx_position,
            Tx_position,
            deg,
            frequency,
            max_sh_band,
            LOS
        )
