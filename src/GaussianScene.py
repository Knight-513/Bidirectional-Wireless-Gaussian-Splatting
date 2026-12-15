import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass
from scipy.spatial import cKDTree
from typing import Optional, Union
from dataclass_wizard import YAMLWizard
from plyfile import PlyData, PlyElement


class GaussianPointCloudScene(torch.nn.Module):

    @dataclass
    class PointCloudSceneConfig(YAMLWizard):
        num_of_features: int = 282 #(4+3+2+136*2)

        max_num_points_ratio: Optional[float] = None
        
        max_initial_covariance: Optional[float] = None

        initial_alpha: float = 0.0

        initial_gamma: float = 0.0
        initial_covariance_ratio: float = 0.1


    def __init__(
        self,
        Ellipsoid: Union[np.ndarray, torch.Tensor],
        config: PointCloudSceneConfig,
        Ellipsoid_features: Optional[torch.Tensor] = None,
        #point_object_id: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        assert len(Ellipsoid.shape) == 2, "Ellipsoid must be a 2D array"
        assert Ellipsoid.shape[1] == 3, "Ellipsoid must have 3 columns(x,y,z)"
        # convert Ellipsoid to float32
        if isinstance(Ellipsoid, np.ndarray):
            Ellipsoid = torch.tensor(Ellipsoid, dtype=torch.float32)


        # Remain to do in the future (******************)

        self.config = config

        if config.max_num_points_ratio is not None:  
                                                       
            num_points = Ellipsoid.shape[0]
            max_num_points = int(num_points * config.max_num_points_ratio)
            assert max_num_points > num_points, "max_num_points_ratio should be greater than 1.0"
            Ellipsoid = torch.cat(
                [Ellipsoid, torch.zeros((max_num_points - num_points, 3))], dim=0)
            if Ellipsoid_features is not None:
                Ellipsoid_features = torch.cat(
                    [Ellipsoid_features, torch.zeros((max_num_points - num_points, config.num_of_features))], dim=0)
                
        Ellipsoid = Ellipsoid.contiguous()
        self.Ellipsoid = nn.Parameter(Ellipsoid.requires_grad_(True))
        if Ellipsoid_features is not None:
            pass
        else:
            Ellipsoid_features = torch.zeros(self.Ellipsoid.shape[0], self.config.num_of_features)
        self.Ellipsoid_features = nn.Parameter(Ellipsoid_features.contiguous().requires_grad_(True))
        


        self.register_buffer(
            "point_invalid_mask",
            torch.zeros(self.Ellipsoid.shape[0], dtype=torch.int8)
        )

        if config.max_num_points_ratio is not None:
            self.point_invalid_mask[num_points:] = 1


    def forward(self):
        return self.Ellipsoid, self.Ellipsoid_features

    def initialize(self):
        with torch.no_grad():
            """
            estimate the initial covariance matrix as an isotropic Gaussian
            with axes equal to the mean of the distance to the closest three points. (KNN)
            """
            #Initialize the covariance matrix
            self.Ellipsoid_np = self.Ellipsoid[self.point_invalid_mask == 0].detach().cpu().numpy()  # shape: [num_points, 3]
            nearest_neighbor_tree = cKDTree(self.Ellipsoid_np)
            nearest_three_neighbor_distance, _ = nearest_neighbor_tree.query(
                self.Ellipsoid_np, k=3 + 1)
            
            initial_covariance = np.mean(nearest_three_neighbor_distance[:, 1:], axis=1) * \
                self.config.initial_covariance_ratio
            
            # clip the initial covariance to [1e-6, inf]
            initial_covariance = np.clip(
                initial_covariance, 1e-6, self.config.max_initial_covariance)
            
            # s is log of the covariance, so we take log of the initial covariance
            self.Ellipsoid_features[(self.point_invalid_mask == 0), 4:7] = torch.tensor(np.log(initial_covariance), dtype=torch.float32).unsqueeze(1)

            # for rotation quaternion, we set it to random normalized value 
            # Setting Ellipsoid_features[:, 0] to 1.0 and Ellipsoid_features[:, 1:4] to 0.0 is also a good choice

            self.Ellipsoid_features[:, 0:4] = torch.rand_like(
                self.Ellipsoid_features[:, 0:4])
            self.Ellipsoid_features[:, 0:4] = self.Ellipsoid_features[:, 0:4] / \
                torch.norm(self.Ellipsoid_features[:, 0:4], dim=1, keepdim=True)

            # for alpha before sigmoid, we set it to 0.0, so sigmoid(alpha) is 0.5
            # self.Ellipsoid_features[:, 7] = 0.0
            self.Ellipsoid_features[:, 7] = self.config.initial_alpha

            # for gamma before exp, we set it to 0.0, so exp(gamma) is 1.0
            self.Ellipsoid_features[:, 8] = self.config.initial_gamma


            self.Ellipsoid_features[:, 9] = 1.0
            self.Ellipsoid_features[:, 10:145] = 0.0

            self.Ellipsoid_features[:, 145] = 1.0
            self.Ellipsoid_features[:, 146:281] = 0.0

            wavelength = 299792458.0 / 6e9
            scatter_costant =  np.exp(wavelength/4*np.pi) 

            self.Ellipsoid_features[:, 281] = np.log(scatter_costant-1)# log of the scattering constant

            


    def _logit(self, x: torch.Tensor) -> torch.Tensor: # sigmoid inverse
        return torch.log(x / (1.0 - x))

    def to_parquet(self, path: str): # save the Radiomap to a parquet file

        Ellipsoid_df = pd.DataFrame(
            self.Ellipsoid.detach().cpu().numpy(), columns=["x", "y", "z"])
        feature_columns = [f"cov_q{i}" for i in range(4)] + \
            [f"cov_s{i}" for i in range(3)] + \
            [f"alpha"] + \
            [f"gamma"] + \
            [f"Re_sh{i}" for i in range(136)] + \
            [f"Im_sh{i}" for i in range(136)]
        Ellipsoid_features_df = pd.DataFrame(
            self.Ellipsoid_features.detach().cpu().numpy(), columns=feature_columns)
        scene_df = pd.concat([Ellipsoid_df, Ellipsoid_features_df], axis=1)
        scene_df.to_parquet(path)

    def to_ply(self, path: str):    # save the Scene's Radiomap to a ply file
        xyz = self.Ellipsoid.detach().cpu().numpy()
        features = self.Ellipsoid_features.detach().cpu()
        normals = np.zeros_like(xyz)
        f_sh = features[:, 9:].reshape(-1, 2, 136)
        f_dc = f_sh[..., 0].numpy()
        f_rest = f_sh[..., 1:].reshape(-1, 270).numpy()
        gamma = features[:, 8:9].numpy()
        opacities = features[:, 7:8].numpy()
        scale = features[:, 4:7].numpy()
        rotation = features[:, [3, 0, 1, 2]].numpy()

        def construct_list_of_attributes():
            l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
            # All channels except the 3 DC
            for i in range(f_dc.shape[1]):
                l.append('f_dc_{}'.format(i))
            for i in range(f_rest.shape[1]):
                l.append('f_rest_{}'.format(i))
            l.append('gamma')
            l.append('opacity')
            for i in range(scale.shape[1]):
                l.append('scale_{}'.format(i))
            for i in range(rotation.shape[1]):
                l.append('rot_{}'.format(i))
            return l

        dtype_full = [(attribute, 'f4') for attribute in construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, gamma, opacities, scale, rotation), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    @staticmethod
    def from_parquet(path: str, config=PointCloudSceneConfig()):
        scene_df = pd.read_parquet(path)
        feature_columns = [f"cov_q{i}" for i in range(4)] + \
            [f"cov_s{i}" for i in range(3)] + \
            [f"alpha"] + \
            [f"gamma"] + \
            [f"Re_sh{i}" for i in range(136)] + \
            [f"Im_sh{i}" for i in range(136)]

        Ellipsoid = scene_df[["x", "y", "z"]].to_numpy()

        if not set(feature_columns).issubset(set(scene_df.columns)):
            scene = GaussianPointCloudScene(
                Ellipsoid, config)

            scene.initialize()
        else:
            Ellipsoid_features = torch.from_numpy(
                scene_df[feature_columns].to_numpy())
            scene = GaussianPointCloudScene(
                Ellipsoid, config, Ellipsoid_features = Ellipsoid_features)
        return scene
    
    @staticmethod
    def from_ply(path: str, config=PointCloudSceneConfig()): # read data from a ply file
        ply_data = PlyData.read(path)
        vertex_data = ply_data['vertex'].data

        x = vertex_data['x']
        y = vertex_data['y']
        z = vertex_data['z']
        Ellipsoid = np.vstack((x, y, z)).T
        feature_columns = [f"cov_q{i}" for i in range(4)] + \
            [f"cov_s{i}" for i in range(3)] + \
            [f"alpha"] + \
            [f"gamma"] + \
            [f"Re_sh{i}" for i in range(136)] + \
            [f"Im_sh{i}" for i in range(136)]

        if not all(col in vertex_data.dtype.names for col in feature_columns):
            scene = GaussianPointCloudScene(Ellipsoid, config)
            scene.initialize()
            #print("Warning: PLY file does not contain all features, initializing the scene with default values.")
        else:
            Ellipsoid_features = np.vstack([vertex_data[col] for col in feature_columns]).T
            Ellipsoid_features = torch.from_numpy(Ellipsoid_features)
            scene = GaussianPointCloudScene(Ellipsoid, config, Ellipsoid_features=Ellipsoid_features)

        return scene

    



    

