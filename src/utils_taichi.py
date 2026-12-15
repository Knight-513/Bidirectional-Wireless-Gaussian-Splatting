import torch
import taichi as ti
import taichi.math as tm

mat2x3f = ti.types.matrix(n=2, m=3, dtype=ti.f32)
mat9x9f = ti.types.matrix(n=9, m=9, dtype=ti.f32)
mat9x3f = ti.types.matrix(n=9, m=3, dtype=ti.f32)
mat4x9f = ti.types.matrix(n=4, m=9, dtype=ti.f32)
mat9x4f = ti.types.matrix(n=9, m=4, dtype=ti.f32)
mat25x2f = ti.types.matrix(n=25, m=2, dtype=ti.f32)
mat25x3f = ti.types.matrix(n=25, m=3, dtype=ti.f32)
vec25f = ti.types.vector(25, ti.f32)
mat16x2f = ti.types.matrix(n=16, m=2, dtype=ti.f32)
mat16x3f = ti.types.matrix(n=16, m=3, dtype=ti.f32)
vec16f = ti.types.vector(16, ti.f32)

# This function is used to convert a list of tensors to a tensor
def from_tensor_list_to_tensor(list):
    tensor = torch.stack(list)
    return tensor

@ti.func
def Sigmoid(x):
    return 1 / (1 + ti.exp(-x))

@ti.func
def softplus(x):
    
    return ti.log(1 + ti.exp(x))


@ti.func
def project_Rotation_jacobian(
    normal_vector: tm.vec3,
):
    T = get_rotation_matrix(normal_vector)

    # d_uv_d_translation_camera = \left[\begin{matrix}\frac{K_{0, 0}}{t_{2, 0}} & \frac{K_{0, 1}}{t_{2, 0}} & \frac{- K_{0, 0} t_{0, 0} - K_{0, 1} t_{1, 0}}{t_{2, 0}^{2}}\\\frac{K_{1, 0}}{t_{2, 0}} & \frac{K_{1, 1}}{t_{2, 0}} & \frac{- K_{1, 0} t_{0, 0} - K_{1, 1} t_{1, 0}}{t_{2, 0}^{2}}\end{matrix}\right]
    d_xy_2D_d_Antenna = mat2x3f([
                            [1.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0]])
    d_Antenna_d_world = T
    d_xy_2D_d_pos_3D = d_xy_2D_d_Antenna @ d_Antenna_d_world  # 2 x 3
    return d_xy_2D_d_pos_3D

@ti.func
def norm_gradient_q(q):

    norm = q.norm()
    grad = tm.mat4([[0.0, 0.0, 0.0, 0.0] for _ in range(4)])

    for i in range(4):
        for j in range(4):
            if i == j:
                grad[i, j] = 1 / norm - (q[i] * q[j]) / (norm**3)
            else:
                grad[i, j] = - (q[i] * q[j]) / (norm**3)
    return grad

@ti.func
def norm_gradient_normal(n):
    norm = n.norm()
    grad = tm.mat3([[0.0, 0.0, 0.0] for _ in range(3)])

    for i in range(3):
        for j in range(3):
            if i == j:
                grad[i, j] = 1 / norm - (n[i] * n[j]) / (norm**3)
            else:
                grad[i, j] = - (n[i] * n[j]) / (norm**3)
    return grad

@ti.func
def get_point_conic_and_rescale(
    gaussian_covariance: ti.math.mat2,
) -> ti.math.vec4:
    # Apply low-pass filter: every Gaussian should be at least one pixel wide/high. Discard 3rd row and column.
    # https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d/cuda_rasterizer/forward.cu#L108-L111
    det_cov_prefilter = gaussian_covariance.determinant()
    gaussian_covariance[0, 0] += 0.3
    gaussian_covariance[1, 1] += 0.3
    det_cov = gaussian_covariance.determinant()
    rescale = tm.sqrt(ti.max(0.0, det_cov_prefilter / det_cov))
    inv_cov = (1.0 / det_cov) * \
        tm.mat2([[gaussian_covariance[1, 1], -gaussian_covariance[0, 1]],
                      [-gaussian_covariance[1, 0], gaussian_covariance[0, 0]]]) 
    conic_and_rescale = tm.vec4([inv_cov[0, 0], inv_cov[0, 1], inv_cov[1, 1]], rescale)
    return conic_and_rescale

@ti.func
def get_point_probability_density_from_conic_and_rescale(
    gaussian_mean: ti.math.vec2,
    conic_and_rescale: ti.math.vec4,
) -> ti.f32:
    xy_mean = - gaussian_mean
    exponent = -0.5 * (xy_mean.x * xy_mean.x * conic_and_rescale.x + xy_mean.y * xy_mean.y * conic_and_rescale.z) \
        - xy_mean.x * xy_mean.y * conic_and_rescale.y
    return ti.exp(exponent) * conic_and_rescale.w

@ti.func
def get_exp_from_conic_and_rescale(
    Antenna_pos_2D: ti.math.vec2,
    gaussian_mean: ti.math.vec2,
    conic_and_rescale: ti.math.vec4,
) -> ti.f32:
    xy_mean = Antenna_pos_2D - gaussian_mean
    exponent = -0.5 * (xy_mean.x * xy_mean.x * conic_and_rescale.x + xy_mean.y * xy_mean.y * conic_and_rescale.z) \
        - xy_mean.x * xy_mean.y * conic_and_rescale.y
    return ti.exp(exponent) * conic_and_rescale.w

@ti.func
def grad_exp_from_conic_and_rescale(
    xy_2D: ti.math.vec2,
    conic_and_rescale: ti.math.vec4,
):  
    xy_mean = - xy_2D

    inv_cov = ti.math.mat2([[conic_and_rescale.x, conic_and_rescale.y], [conic_and_rescale.y, conic_and_rescale.z]])

    cov_inv_xy_mean = inv_cov @ xy_mean

    xy_mean_T_cov_inv_xy_mean = xy_mean @ cov_inv_xy_mean

    exponent = -0.5 * xy_mean_T_cov_inv_xy_mean

    p = ti.exp(exponent) * conic_and_rescale.w

    d_p_d_xy_2D = p * cov_inv_xy_mean
    xy_mean_outer_xy_mean = xy_mean.outer_product(xy_mean)
    d_p_d_cov_2D = 0.5 * p * (inv_cov @
                           xy_mean_outer_xy_mean @ inv_cov)
    # known caveat: we don't intend to differentiate w.r.t. rescale
    return p, d_p_d_xy_2D, d_p_d_cov_2D

@ti.func
def rotation_matrix_from_quaternion(q: tm.vec4) -> tm.mat3:
    """
    Convert a quaternion to a rotation matrix.
    """
    xx = q.x * q.x
    yy = q.y * q.y
    zz = q.z * q.z
    xy = q.x * q.y
    xz = q.x * q.z
    yz = q.y * q.z
    wx = q.w * q.x
    wy = q.w * q.y
    wz = q.w * q.z
    return ti.math.mat3([
        [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
        [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
        [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)]
    ])

@ti.func
def Scale_matrix_from_scale_feature(s: tm.vec3) -> tm.mat3:
    """
    Convert a scale feature to a scale matrix.
    """
    S = tm.mat3([
        [s.x, 0, 0],
        [0, s.y, 0],
        [0, 0, s.z]
    ])

    return S


@ti.func
def project_covariance_jacobian(
        direct: tm.vec3,
        cov_rotation: tm.vec4,
        cov_scale: tm.vec3,
    ):
        """
        Project the Gaussian point to camera space, with jacobian.
        """
        J = mat2x3f([[1.0,0.0,0.0],[0.0,1.0,0.0]])
        
        R = rotation_matrix_from_quaternion(cov_rotation)

        exp_cov_scale = ti.math.exp(cov_scale)

        S = ti.math.mat3([
            [exp_cov_scale.x, 0, 0],
            [0, exp_cov_scale.y, 0],
            [0, 0, exp_cov_scale.z]
        ])

        M = R @ S

        W =  get_rotation_matrix(direct)

        U = J @ W  # 2x3
        # Sigma' = U @ Sigma @ U^T, so
        # d_Sigma' / d_Sigma =
        # \left[\begin{matrix}U_{0, 0}^{2} & U_{0, 0} U_{0, 1} & U_{0, 0} U_{0, 2} & U_{0, 0} U_{0, 1} & U_{0, 1}^{2} & U_{0, 1} U_{0, 2} & U_{0, 0} U_{0, 2} & U_{0, 1} U_{0, 2} & U_{0, 2}^{2}\\U_{0, 0} U_{1, 0} & U_{0, 0} U_{1, 1} & U_{0, 0} U_{1, 2} & U_{0, 1} U_{1, 0} & U_{0, 1} U_{1, 1} & U_{0, 1} U_{1, 2} & U_{0, 2} U_{1, 0} & U_{0, 2} U_{1, 1} & U_{0, 2} U_{1, 2}\\U_{0, 0} U_{1, 0} & U_{0, 1} U_{1, 0} & U_{0, 2} U_{1, 0} & U_{0, 0} U_{1, 1} & U_{0, 1} U_{1, 1} & U_{0, 2} U_{1, 1} & U_{0, 0} U_{1, 2} & U_{0, 1} U_{1, 2} & U_{0, 2} U_{1, 2}\\U_{1, 0}^{2} & U_{1, 0} U_{1, 1} & U_{1, 0} U_{1, 2} & U_{1, 0} U_{1, 1} & U_{1, 1}^{2} & U_{1, 1} U_{1, 2} & U_{1, 0} U_{1, 2} & U_{1, 1} U_{1, 2} & U_{1, 2}^{2}\end{matrix}\right]
        # as Sigma' and Sigma are matrix and the derivative is a tensor, so we use a 2x2x3x3 tensor to represent the derivative
        # However, taichi does not support tensor well, so we flatten the tensor to a matrix 4x9
        d_Sigma_prime_d_Sigma = mat4x9f([
            [U[0, 0] * U[0, 0], U[0, 0] * U[0, 1], U[0, 0] * U[0, 2], U[0, 0] * U[0, 1], U[0, 1] *
                U[0, 1], U[0, 1] * U[0, 2], U[0, 0] * U[0, 2], U[0, 1] * U[0, 2], U[0, 2] * U[0, 2]],
            [U[0, 0] * U[1, 0], U[0, 0] * U[1, 1], U[0, 0] * U[1, 2], U[0, 1] * U[1, 0], U[0, 1] *
                U[1, 1], U[0, 1] * U[1, 2], U[0, 2] * U[1, 0], U[0, 2] * U[1, 1], U[0, 2] * U[1, 2]],
            [U[0, 0] * U[1, 0], U[0, 1] * U[1, 0], U[0, 2] * U[1, 0], U[0, 0] * U[1, 1], U[0, 1] *
                U[1, 1], U[0, 2] * U[1, 1], U[0, 0] * U[1, 2], U[0, 1] * U[1, 2], U[0, 2] * U[1, 2]],
            [U[1, 0] * U[1, 0], U[1, 0] * U[1, 1], U[1, 0] * U[1, 2], U[1, 0] * U[1, 1], U[1, 1]
                * U[1, 1], U[1, 1] * U[1, 2], U[1, 0] * U[1, 2], U[1, 1] * U[1, 2], U[1, 2] * U[1, 2]]
        ])
        # d_Sigma_d_M is 3x3x3x3 tensor, we flatten it to a matrix 9x9
        # \left[\begin{matrix}2 m_{00} & 2 m_{01} & 2 m_{02} & 0 & 0 & 0 & 0 & 0 & 0\\m_{10} & m_{11} & m_{12} & m_{00} & m_{01} & m_{02} & 0 & 0 & 0\\m_{20} & m_{21} & m_{22} & 0 & 0 & 0 & m_{00} & m_{01} & m_{02}\\m_{10} & m_{11} & m_{12} & m_{00} & m_{01} & m_{02} & 0 & 0 & 0\\0 & 0 & 0 & 2 m_{10} & 2 m_{11} & 2 m_{12} & 0 & 0 & 0\\0 & 0 & 0 & m_{20} & m_{21} & m_{22} & m_{10} & m_{11} & m_{12}\\m_{20} & m_{21} & m_{22} & 0 & 0 & 0 & m_{00} & m_{01} & m_{02}\\0 & 0 & 0 & m_{20} & m_{21} & m_{22} & m_{10} & m_{11} & m_{12}\\0 & 0 & 0 & 0 & 0 & 0 & 2 m_{20} & 2 m_{21} & 2 m_{22}\end{matrix}\right]
        d_Sigma_d_M = mat9x9f([
            [2 * M[0, 0], 2 * M[0, 1], 2 * M[0, 2], 0, 0, 0, 0, 0, 0],
            [M[1, 0], M[1, 1], M[1, 2], M[0, 0], M[0, 1], M[0, 2], 0, 0, 0],
            [M[2, 0], M[2, 1], M[2, 2], 0, 0, 0, M[0, 0], M[0, 1], M[0, 2]],
            [M[1, 0], M[1, 1], M[1, 2], M[0, 0], M[0, 1], M[0, 2], 0, 0, 0],
            [0, 0, 0, 2 * M[1, 0], 2 * M[1, 1], 2 * M[1, 2], 0, 0, 0],
            [0, 0, 0, M[2, 0], M[2, 1], M[2, 2], M[1, 0], M[1, 1], M[1, 2]],
            [M[2, 0], M[2, 1], M[2, 2], 0, 0, 0, M[0, 0], M[0, 1], M[0, 2]],
            [0, 0, 0, M[2, 0], M[2, 1], M[2, 2], M[1, 0], M[1, 1], M[1, 2]],
            [0, 0, 0, 0, 0, 0, 2 * M[2, 0], 2 * M[2, 1], 2 * M[2, 2]]
        ])

        d_Sigma_prime_d_M = d_Sigma_prime_d_Sigma @ d_Sigma_d_M  # 4x9
        # M = R @ S, so d_M / d_S = R
        # \left[\begin{matrix}R_{0, 0} & 0 & 0\\0 & R_{0, 1} & 0\\0 & 0 & R_{0, 2}\\R_{1, 0} & 0 & 0\\0 & R_{1, 1} & 0\\0 & 0 & R_{1, 2}\\R_{2, 0} & 0 & 0\\0 & R_{2, 1} & 0\\0 & 0 & R_{2, 2}\end{matrix}\right]
        d_M_d_S = mat9x3f([
            [R[0, 0], 0, 0],
            [0, R[0, 1], 0],
            [0, 0, R[0, 2]],
            [R[1, 0], 0, 0],
            [0, R[1, 1], 0],
            [0, 0, R[1, 2]],
            [R[2, 0], 0, 0],
            [0, R[2, 1], 0],
            [0, 0, R[2, 2]],
        ])
        d_S_d_s = ti.math.mat3([
            [exp_cov_scale.x, 0, 0],
            [0, exp_cov_scale.y, 0],
            [0, 0, exp_cov_scale.z]
        ])
        d_Sigma_prime_d_s = d_Sigma_prime_d_M @ d_M_d_S  @ d_S_d_s  # 4x3

        # d_M / dq is 4x3x3 tensor, we flatten it to a matrix 9 x 4
        # \left[\begin{matrix}0 & - 4 s_{00} y & - 4 s_{00} z & 0\\2 s_{11} y & 2 s_{11} x & - 2 s_{11} w & - 2 s_{11} z\\2 s_{22} z & 2 s_{22} w & 2 s_{22} x & 2 s_{22} y\\2 s_{00} y & 2 s_{00} x & 2 s_{00} w & 2 s_{00} z\\- 4 s_{11} x & 0 & - 4 s_{11} z & 0\\- 2 s_{22} w & 2 s_{22} z & 2 s_{22} y & - 2 s_{22} x\\2 s_{00} z & - 2 s_{00} w & 2 s_{00} x & - 2 s_{00} y\\2 s_{11} w & 2 s_{11} z & 2 s_{11} y & 2 s_{11} x\\- 4 s_{22} x & - 4 s_{22} y & 0 & 0\end{matrix}\right]
        s = exp_cov_scale
        q = cov_rotation/cov_rotation.norm()
        d_M_d_Q = mat9x4f([
            [0, -4 * s.x * q.y, -4 * s.x * q.z, 0],
            [2 * s.y * q.y, 2 * s.y * q.x, -2 * s.y * q.w, -2 * s.y * q.z],
            [2 * s.z * q.z, 2 * s.z * q.w, 2 * s.z * q.x, 2 * s.z * q.y],
            [2 * s.x * q.y, 2 * s.x * q.x, 2 * s.x * q.w, 2 * s.x * q.z],
            [-4 * s.y * q.x, 0, -4 * s.y * q.z, 0],
            [-2 * s.z * q.w, 2 * s.z * q.z, 2 * s.z * q.y, -2 * s.z * q.x],
            [2 * s.x * q.z, -2 * s.x * q.w, 2 * s.x * q.x, -2 * s.x * q.y],
            [2 * s.y * q.w, 2 * s.y * q.z, 2 * s.y * q.y, 2 * s.y * q.x],
            [-4 * s.z * q.x, -4 * s.z * q.y, 0, 0]
        ])
        d_Q_d_q = norm_gradient_q(cov_rotation)  # 4x4
        d_Sigma_prime_d_q = d_Sigma_prime_d_M @ d_M_d_Q @ d_Q_d_q  # 4x4
        return d_Sigma_prime_d_q, d_Sigma_prime_d_s



@ti.func
def Distance3D(Ellipsoid_position: tm.vec3,
               Antenna_position: tm.vec3,
               normal_vector: tm.vec3        
               ):
    # Ellipsoid_position: the position of the ellipsoid
    # Antenna_position: the position of the antenna
    # normal_vector: the normal vector of the propagation_path's normal plane
    
    D=-tm.dot(normal_vector,Antenna_position)
    
    # Calculate the distance between the normal plane and the ellipsoid
    Distance3D = (tm.dot(normal_vector,Ellipsoid_position)+D)/normal_vector.norm()

    return Distance3D 


@ti.func
def get_rotation_matrix(normal_vector:tm.vec3,
                        )->tm.mat3:
    
    rotation_matrix = tm.eye(3)
    # Get the z-axis
    z_axis = tm.vec3([0.0, 0.0, 1.0])
    #z_axis=target_vector

    # if the normal vector is already z-axis, return identity matrix
    diff=(normal_vector - z_axis).norm()
    diff_inverse = (z_axis + normal_vector).norm()
    if diff<1e-6:
        rotation_matrix = rotation_matrix
    elif diff_inverse<1e-6:
        auxiliary_vector = tm.vec3([1.0, 0.0, 0.0])
        rotation_axis = tm.cross(normal_vector, auxiliary_vector)
        rotation_axis = tm.normalize(rotation_axis)  # Nomalization
        cos_angle = tm.dot(normal_vector, z_axis)
        sin_angle = ti.sqrt(1 - cos_angle ** 2) #ok

        # Calculate the rotation matrix based on Rodrigues' rotation formula
        K = tm.mat3([
            [0, -rotation_axis.z, rotation_axis.y],
            [rotation_axis.z, 0, -rotation_axis.x],
            [-rotation_axis.y, rotation_axis.x, 0]
        ])

        rotation_matrix = tm.eye(3) + sin_angle * K + (1 - cos_angle) * (K @ K)
    else:
        # Calculate the rotation axis and angle
        rotation_axis = tm.cross(normal_vector, z_axis)
        rotation_axis = tm.normalize(rotation_axis)  # Nomalization
        cos_angle = tm.dot(normal_vector, z_axis)
        sin_angle = ti.sqrt(1 - cos_angle ** 2)

        # Calculate the rotation matrix based on Rodrigues' rotation formula
        K = tm.mat3([
            [0, -rotation_axis.z, rotation_axis.y],
            [rotation_axis.z, 0, -rotation_axis.x],
            [-rotation_axis.y, rotation_axis.x, 0]
        ])

    
        rotation_matrix = tm.eye(3) + sin_angle * K + (1 - cos_angle) * (K @ K)
    
    return rotation_matrix

@ti.kernel
def wireless_propagation(Ellipsoid_indice: ti.i32,
                         Ellipsoid_position: ti.types.ndarray(ti.f32, ndim=2),
                         Antenna_position: ti.types.ndarray(ti.f32, ndim=1),
                         Distance_3D: ti.types.ndarray(ti.f32, ndim=1),
                         normal_vector: ti.types.ndarray(ti.f32, ndim=1)
                         ):
    
    # Ellipsoid_position: the position of the ellipsoid
    # Antenna_position: the position of the antenna
    # Cov_3D: the covariance matrix of the ellipsoid
    # Ellipsoid_indice: the indice of the ellipsoid which we want to calculate the path loss

    # Firstly, get normal vector of propagation_path's normal plane
    pos_Ell=tm.vec3(Ellipsoid_position[Ellipsoid_indice,0],Ellipsoid_position[Ellipsoid_indice,1],Ellipsoid_position[Ellipsoid_indice,2])

    pos_Ant=tm.vec3(Antenna_position[0],Antenna_position[1],Antenna_position[2])

    normal_vec=tm.vec3(normal_vector[0],normal_vector[1],normal_vector[2])
    # Then, calculate the distance between the normal plane and the all related ellipsoid

    Distance_3D[Ellipsoid_indice]=Distance3D(pos_Ell,pos_Ant,normal_vec)

    #Filter valid ellipsoids

    for i in range(Ellipsoid_position.shape[0]):
        pos_temp=tm.vec3(Ellipsoid_position[i,0],Ellipsoid_position[i,1],Ellipsoid_position[i,2])
        Temp=Distance3D(pos_temp,pos_Ant,normal_vec)
        if Temp < Distance_3D[Ellipsoid_indice]:
            Distance_3D[i]=Temp
        else:
            continue


@ti.func
def Projection_2D(Relevant_Ellipsoid_position:tm.vec3,
                  Relevant_Cov_3D:tm.mat3, 
                  Antenna_position:tm.vec3,
                  normal_vector:tm.vec3,      
                  ):

    # Relevant_Ellipsoid_position: the position of the ellipsoid related to this propagation path
    # Relevant_Cov_3D: the covariance matrix of the ellipsoid related to this propagation path
    # Antenna_position: the position of the antenna
    # normal_vector: the normal vector of the propagation_path's normal plane
    # Cov_2D: the covariance matrix of the projected ellipsoid in the normal plane
    # Ellipsoid_position_2D: the projected position of the ellipsoid on the propagation_path's normal plane
    # Antenna_position_2D: the projected position of the antenna on the propagation_path's normal plane

    #Initialize the rotation matrix
    rotation_matrix = get_rotation_matrix(normal_vector)
    #Constrain the indices of point, avoid calculating useless ellipsoid in this path 

    rotated_antenna_pos=rotation_matrix @ Antenna_position

    Transform_matrix = tm.mat4([
        [rotation_matrix[0, 0], rotation_matrix[0, 1], rotation_matrix[0, 2], -rotated_antenna_pos[0]],
        [rotation_matrix[1, 0], rotation_matrix[1, 1], rotation_matrix[1, 2], -rotated_antenna_pos[1]],
        [rotation_matrix[2, 0], rotation_matrix[2, 1], rotation_matrix[2, 2], -rotated_antenna_pos[2]],
        [0, 0, 0, 1]
    ]) #rotated_antenna_pos is set to be zero
    
    homogeneous_pos = tm.vec4(Relevant_Ellipsoid_position.x, Relevant_Ellipsoid_position.y, Relevant_Ellipsoid_position.z, 1.0)

    rotated_point = Transform_matrix @ homogeneous_pos

    Ellipsoid_position_2D = tm.vec2(rotated_point.x, rotated_point.y)

    Antenna_position_2D = tm.vec2(rotated_antenna_pos[0] - rotated_antenna_pos[0], rotated_antenna_pos[1] - rotated_antenna_pos[1]) 
    
    rotated_cov_matrix = rotation_matrix @ Relevant_Cov_3D @ rotation_matrix.transpose()

    Cov_2D = ti.math.mat2([
        [rotated_cov_matrix[0, 0], rotated_cov_matrix[0, 1]],
        [rotated_cov_matrix[1, 0], rotated_cov_matrix[1, 1]]
    ])

    return Ellipsoid_position_2D, Cov_2D, Antenna_position_2D

@ti.func
def steering_vector_UPA(row, col, theta, phi, wavelength, vertical_spacing, horizontal_spacing, csi: tm.vec2):
    csi_steeringvector = mat16x2f(0.0)


    offset_x = 0.0
    offset_y = -(col - 1) * vertical_spacing / 2
    offset_z = (row - 1) *  horizontal_spacing/ 2

    Direction_vector = tm.vec3([0.0, tm.sin(phi) * tm.sin(theta), tm.cos(theta)]) 

    for i in range(row):
        for j in range(col):
            positions = tm.vec3(0.0 + offset_x , j * vertical_spacing + offset_y, -i * horizontal_spacing + offset_z)

            phase_shifts = 2 * tm.pi / wavelength * tm.dot(positions, Direction_vector)
            complex_phase_shifts = tm.vec2(tm.cos(phase_shifts), tm.sin(phase_shifts))
            complex_csi = tm.cmul(csi, complex_phase_shifts)
            csi_steeringvector[i + j * row, 0] = complex_csi.x
            csi_steeringvector[i + j * row, 1] = complex_csi.y

    return csi_steeringvector

@ti.func
def get_steering_vector_conj(row, col, theta, phi, wavelength, vertical_spacing, horizontal_spacing):
    steeringvector_conj = mat16x2f(0.0)

    offset_x = 0.0
    offset_y = -(col - 1) * vertical_spacing / 2
    offset_z = (row - 1) *  horizontal_spacing/ 2

    Direction_vector = tm.vec3([0.0, tm.sin(phi) * tm.sin(theta), tm.cos(theta)]) 

    for i in range(row):
        for j in range(col):
            positions = tm.vec3(0.0 + offset_x , j * vertical_spacing + offset_y, -i * horizontal_spacing + offset_z)

            phase_shifts = 2 * tm.pi / wavelength * tm.dot(positions, Direction_vector)
            complex_phase_shifts = tm.vec2(tm.cos(phase_shifts), tm.sin(phase_shifts))
            steeringvector_conj[i + j * row, 0] = complex_phase_shifts.x
            steeringvector_conj[i + j * row, 1] = -complex_phase_shifts.y

    return steeringvector_conj



def get_position(row, col, horizontal_spacing, vertical_spacing):  
    positions =  torch.zeros((row*col, 3), dtype=torch.float32, device='cuda')
    for i in range(row):
        for j in range(col):
            positions[i + j*row] = torch.tensor([0, j*vertical_spacing, -i*horizontal_spacing], dtype=torch.float32, device='cuda')
    
    # Center the panel around the origin
    offset = torch.tensor([0, -(col - 1) * horizontal_spacing / 2, (row - 1) * vertical_spacing / 2], dtype=torch.float32, device='cuda')
    positions += offset
    return positions.T

class Signal2Spectrum:
    def __init__(self, frequency, row, col):
        self.lamda = 299792458.0 / frequency
        self.antenna_loc = get_position(row, col, 0.5*self.lamda, 0.5*self.lamda)
        self.theory_phase = self._calculate_theory_phase()

    def _calculate_theory_phase(self):
        """ Calculates theoretical phase difference over both azimuthal and elevation angle. """
        azimuth = torch.linspace(-89.0, 90.0, 180).to('cuda') / 180.0 * torch.pi
        elevation = torch.linspace(1.0, 180.0, 180).to('cuda') / 180.0 * torch.pi

        # azimuth[0,1,..0,1..], elevation [0,0,..1,1..]
        elevation_grid, azimuth_grid = torch.meshgrid(elevation, azimuth, indexing="ij")

        azimuth_grid = azimuth_grid.to('cuda').reshape(-1)
        elevation_grid = elevation_grid.to('cuda').reshape(-1)

        theory_dis_diff = (self.antenna_loc[1, :].unsqueeze(-1) * torch.sin(azimuth_grid) * torch.sin(elevation_grid) +
                           self.antenna_loc[2, :].unsqueeze(-1) * torch.cos(elevation_grid))
        theory_phase = -2 * torch.pi * theory_dis_diff / self.lamda
        return theory_phase.T

    def gen_spectrum(self, measurements):
        """ Generates spatial spectrum from phase measurements. """
        
        theory_exp = torch.exp(1j * self.theory_phase)

        FinalCSI = theory_exp * measurements.reshape(1, -1)
        
        phase_sum = torch.sum(FinalCSI, dim=1) / self.antenna_loc.shape[1]
        spectrum = torch.abs(phase_sum)

        return spectrum.reshape(180, 180)
    
    def normalize(self, spectrum, spectrum_factor):

        spectrum = (spectrum - spectrum_factor[0])/(spectrum_factor[1]-spectrum_factor[0])

        return spectrum
    
    def denormalize(self, spectrum, spectrum_factor):

        spectrum = spectrum * (spectrum_factor[1]-spectrum_factor[0]) + spectrum_factor[0]
        
        return spectrum
    
    def dBlize(self, spectrum):
        #dBlize = 10 * torch.log10(spectrum / spectrum_factor[1])
        dBlize_spectrum = 10 * torch.log10(spectrum)
        return dBlize_spectrum
    
@ti.func
def grad_SV_angle(row, col, theta, phi, wavelength, vertical_spacing, horizontal_spacing, dL_dSV):
    dSV_dphi = mat16x2f(0.0)
    dSV_dtheta = dSV_dphi
    dL_dphi = 0.0
    dL_dtheta = 0.0    

    offset_x = 0.0
    offset_y = -(col - 1) * vertical_spacing / 2
    offset_z = (row - 1) *  horizontal_spacing/ 2

    Direction_vector = tm.vec3([0.0, tm.sin(phi) * tm.sin(theta), tm.cos(theta)]) 

    for i in range(row):
        for j in range(col):
            positions = tm.vec3(0.0 + offset_x , j * vertical_spacing + offset_y, -i * horizontal_spacing + offset_z)
            phase_shifts = 2 * tm.pi / wavelength * tm.dot(positions, Direction_vector)
            complex_phase_shifts = tm.vec2(tm.cos(phase_shifts), tm.sin(phase_shifts))
            deviated_phi = tm.vec2(0.0,2 * tm.pi / wavelength * positions.y * tm.cos(phi) * tm.sin(theta))
            deviated_theta = tm.vec2(0.0, 2 * tm.pi / wavelength * (- positions.z * tm.sin(theta) + positions.y * tm.sin(phi) * tm.cos(theta)) )
            dSV_dphi_temp = tm.cmul(complex_phase_shifts, deviated_phi)
            dSV_dtheta_temp = tm.cmul(complex_phase_shifts, deviated_theta)

            dSV_dphi[i + j * row, 0] = dSV_dphi_temp.x
            dSV_dphi[i + j * row, 1] = -dSV_dphi_temp.y
            dSV_dtheta[i + j * row, 0] = dSV_dtheta_temp.x
            dSV_dtheta[i + j * row, 1] = -dSV_dtheta_temp.y

    #get dL_dphi , dL_dtheta
    
    for i in ti.ndrange(row*col):
        dL_dphi += 2.0 * tm.cmul(dSV_dphi[i,:], dL_dSV[i,:]).x
        dL_dtheta += 2.0 * tm.cmul(dSV_dtheta[i,:], dL_dSV[i,:]).x


    return dL_dphi, dL_dtheta

@ti.kernel
def compute_grad(phase_sum: ti.types.ndarray(ti.f32, ndim=2), 
                 theory_phase: ti.types.ndarray(ti.f32, ndim=3),
                 grad_result:ti.types.ndarray(ti.f32, ndim=3),
                 ):
    
    for i,j in ti.ndrange(theory_phase.shape[0], theory_phase.shape[1]):

        phase_sum_vec = tm.vec2(phase_sum[i,0], phase_sum[i,1])
        phase_sum_norm = phase_sum_vec.norm()
        
        phase_sum_vec = phase_sum_vec / phase_sum_norm

        theory_phase_conj = tm.vec2(theory_phase[i,j,0], -theory_phase[i,j,1])

        grad_vec = (0.5/16) * tm.cmul(phase_sum_vec, theory_phase_conj)

        for idx in ti.static(range(2)):
            grad_result[i,j,idx] = grad_vec[idx]


