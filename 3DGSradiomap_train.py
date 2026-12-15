import os
os.environ['CUDA_VISIBLE_DEVICES']='0'
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
import matplotlib.pyplot as plt
import argparse
from src.GaussianPointTrainer import GaussianPointCloudTrainer


if __name__ == "__main__":
    plt.switch_backend("agg")
    parser = argparse.ArgumentParser("Train a Gaussian Point Cloud Scene")
    parser.add_argument("--train_config", type=str, required=True)
    parser.add_argument("--gen_template_only",
                        action="store_true", default=False)
    parser.add_argument("--loading_checkpoint", action="store_true", default=False) 
    parser.add_argument("--eval", action="store_true", default=False)
    parser.add_argument("--sensing", action="store_true", default=False) 
    args = parser.parse_args()
    if args.gen_template_only:
        config = GaussianPointCloudTrainer.TrainConfig()
        # convert config to yaml
        config.to_yaml_file(args.train_config)
        exit(0)
    with open(args.train_config, encoding="utf-8") as config_file:
        config = GaussianPointCloudTrainer.TrainConfig.from_yaml(config_file)
    
    if not args.eval:
        trainer = GaussianPointCloudTrainer(config,args.loading_checkpoint,args.sensing)
        trainer.train()
    
    else: 
        trainer = GaussianPointCloudTrainer(config,loading_checkpoint=True,sensing=args.sensing)
        trainer.evalmode(config_yaml_path=args.train_config)
