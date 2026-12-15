import numpy as np
import torch
import torch.utils.data
import os
import random
from tqdm import tqdm
import imageio.v2 as imageio
import re


def cycle(dataloader):
    while True:
        for data in dataloader:
            yield data


def natural_sort_key(s):
    return [int(text) if text.isdigit() else text for text in re.split(r'(\d+)', s)]

def split_dataset(dataset_path, validation, ratio=0.9, sensing=False): #checked
    # randomly split the dataset into training, validation_set and test_set

    if sensing:
        sensing_dir = os.path.join(dataset_path, 'spectrum', 'sensing')
        communication_dir = os.path.join(dataset_path, 'spectrum', 'communication')
        
        sensing_names = sorted([f for f in os.listdir(sensing_dir) if f.endswith('.png')], key=natural_sort_key)
        train_index = np.array([x.split('.')[0] for x in sensing_names])
        
        communication_names = sorted([f for f in os.listdir(communication_dir) if f.endswith('.png')], key=natural_sort_key)
        validation_index = np.array([x.split('.')[0] for x in communication_names])
        
        # shuffle using seed if needed
        # random.seed(102)
        # np.random.shuffle(validation_index)
        
        np.savetxt(os.path.join(dataset_path, "train_index.txt"), train_index, fmt='%s')
        np.savetxt(os.path.join(dataset_path, "validation_index.txt"), validation_index, fmt='%s')
    else:

        spectrum_dir = os.path.join(dataset_path, 'spectrum')
        spt_names = sorted([f for f in os.listdir(spectrum_dir) if f.endswith('.png')], key=natural_sort_key)


        random.shuffle(spt_names)
        index = [x.split('.')[0] for x in spt_names]

        train_len = int(len(index) * ratio)
        train_index = np.array(index[:train_len])
        if validation:
            validation_index = np.array(index[train_len:])
            np.savetxt(os.path.join(dataset_path, "train_index.txt"), train_index, fmt='%s')
            np.savetxt(os.path.join(dataset_path, "validation_index.txt"), validation_index, fmt='%s')
        else:
            test_index = np.array(index[train_len:])
            np.savetxt(os.path.join(dataset_path, "train_index.txt"), train_index, fmt='%s')
            np.savetxt(os.path.join(dataset_path, "test_index.txt"), test_index, fmt='%s')

class CSIDataset(torch.utils.data.Dataset):

    def __init__(self, index, dataset_path: str, Mode: str, sensing = False, shuffle = False, random_seed = None):
        super().__init__()
        self.path = dataset_path
        self.sensing = sensing
        self.Mode = Mode
        self.shuffle = shuffle

        if self.sensing:
            # sensing
            if Mode == 'train':
                self.index = np.loadtxt(index, dtype=str)
                self.spectrum_dir = os.path.join(dataset_path, 'spectrum','sensing')
            else:
                self.index = np.loadtxt(index, dtype=str)
                self.spectrum_dir = os.path.join(dataset_path, 'spectrum','communication')
            
            if Mode == 'train':
                if self.shuffle:
                    if random_seed is not None:
                        np.random.seed(random_seed)
                    np.random.shuffle(self.index)
                subset_ratio = 1.0  #using if you need to test different trainingset_Size
                if subset_ratio < 1.0:
                    total_size = len(self.index)
                    subset_size = int(total_size * subset_ratio)
                    start_idx = total_size - subset_size
                    self.index = self.index[start_idx:]
        else:
            if Mode == 'train':
                self.spectrum_dir = os.path.join(dataset_path, 'spectrum_train')
            else:  
                self.spectrum_dir = os.path.join(dataset_path, 'spectrum_validation')
            
            spectrum_files = sorted([f for f in os.listdir(self.spectrum_dir) if f.endswith('.png')], key=natural_sort_key)
            self.index = np.array([x.split('.')[0] for x in spectrum_files])

            
            if Mode == 'train':

                if self.shuffle:
                    if random_seed is not None:
                        np.random.seed(random_seed)
                    np.random.shuffle(self.index)
                subset_ratio = 1.0  #using if you need to test different trainingset_Size
                if subset_ratio < 1.0:
                    total_size = len(self.index)
                    subset_size = int(total_size * subset_ratio)
                    self.index = self.index[:subset_size]

        self.inputs, self.labels, self.factors, self.CSI_gt = self.read_data()
        
    def extract_number(self):
        string = self.index[0]
        prefix = "spectrum"
        if string.startswith(prefix):
            number_part = string[len(prefix):]
            if number_part.isdigit():
                return int(number_part)
        return None

    def __len__(self):
        # return 1 # for debugging
        return len(self.index)

    def read_data(self) -> torch.Tensor:

        #
        if self.sensing:
            # sensing
            antenna_positions_path = os.path.join(self.path, 'antenna_positions', 'antenna_positions.npy')
            
            if self.Mode == 'train':
                spectrum_factor_path = os.path.join(self.path, 'spectrum_factors', 'sensing', 'factor.npy')
                CSI_gt_path = os.path.join(self.path, 'CSI_recording', 'sensing', 'CSI_recording.npy')
            else:
                spectrum_factor_path = os.path.join(self.path, 'spectrum_factors', 'communication', 'factor.npy')
                CSI_gt_path = os.path.join(self.path, 'CSI_recording', 'communication', 'CSI_recording.npy')
        else:
            if self.Mode == 'train':
                antenna_positions_path = os.path.join(self.path, 'antenna_positions_train', 'antenna_positions.npy')
                spectrum_factor_path = os.path.join(self.path, 'spectrum_factors_train', 'spectrum_factors.npy')
                CSI_gt_path = os.path.join(self.path, 'CSI_recording_train', 'CSI_recording.npy')
            else:
                antenna_positions_path = os.path.join(self.path, 'antenna_positions_validation', 'antenna_positions.npy')
                spectrum_factor_path = os.path.join(self.path, 'spectrum_factors_validation', 'spectrum_factors.npy')
                CSI_gt_path = os.path.join(self.path, 'CSI_recording_validation', 'CSI_recording.npy')

        antenna_positions = np.load(antenna_positions_path)
        spectrum_factor = np.load(spectrum_factor_path)
        CSI_gt = np.load(CSI_gt_path)

        antenna_positions_tensor = torch.zeros((len(self.index), 2,3 ), dtype=torch.float32)
        spectrum_factor_tensor = torch.zeros((len(self.index), 2), dtype=torch.float32)
        CSI_gt_tensor = torch.zeros((len(self.index), 16), dtype=torch.complex64)

        spectrum_gt = torch.zeros((len(self.index), 180*180), dtype=torch.float32)

        ## Load data, each spectrum contains 180x180 pixels(rays)
        for i, index in tqdm(enumerate(self.index), total=len(self.index)):
            spectrum = imageio.imread(os.path.join(self.spectrum_dir, index + '.png')) / 255
            spectrum = torch.tensor(spectrum, dtype=torch.float32).view(-1)     # [180*180, 1] #row by row
            spectrum_gt[i,:] = spectrum

            idx = int(index.replace('spectrum', ''))

            antenna_positions_tensor[i, :] = torch.from_numpy(antenna_positions[idx])
            spectrum_factor_tensor[i, :] = torch.from_numpy(spectrum_factor[idx])
            CSI_gt_tensor[i, :] = torch.from_numpy(CSI_gt[idx])
        
        print("\n" + "="*60)
        print(f"Data loading complete - Mode: {self.Mode}")
        print("="*60)
        print(f"antenna_positions_tensor shape: {antenna_positions_tensor.shape}")
        print(f"spectrum_gt shape: {spectrum_gt.shape}")
        print(f"spectrum_factor_tensor shape: {spectrum_factor_tensor.shape}")
        print(f"CSI_gt_tensor shape: {CSI_gt_tensor.shape}")
        print("="*60 + "\n")

        return antenna_positions_tensor, spectrum_gt, spectrum_factor_tensor, CSI_gt_tensor

    def __getitem__(self, idx):
        
        return self.inputs[idx], self.labels[idx], self.factors[idx], self.CSI_gt[idx]