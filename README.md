# UnbindingFlow
Enhanced Sampling, Public Dataset and Generative Model for Drug-Protein Dissociation Dynamics



# Training 
Coming soon...


# Inferenece
--ode : use ode sampling
```
python inference_MD.py --seed 42 --model_dir workdir_local/train_562_delta10_skip10_20 --ckpt last_model.pt --protein_dynamic --max_sampling_frame=100 --use_existing_cache --inference_list=data/ComplexDynamic/kd_test_list --gpu=4 --out_dir ./results/report/train_562_delta10_skip10_20_ode --ode --inference_steps 10 --samples_per_complex 1 --savings_per_complex 40 --batch_size 1 --actual_steps 20 --no_final_step_noise
```






![](unbindingflow.png)


# Setup Environment

Create a new environment for inference. While in the project directory run 

    conda env create -f environment.yml


or

Install
    
    conda install pytorch torchvision torchaudio pytorch-cuda=11.7 -c pytorch -c nvidia
    conda install -c conda-forge rdkit
    conda install pyg  pyyaml  biopython -c pyg
    pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.0.0+cu117.html
    pip install e3nn  fair-esm spyrmsd


Install

    conda install -c conda-forge openmm pdbfixer libstdcxx-ng openmmforcefields openff-toolkit ambertools=22 compilers biopython





# Reference
```bibtex
@article{li2025enhanced,
  title={Enhanced Sampling, Public Dataset and Generative Model for Drug-Protein Dissociation Dynamics},
  author={Li, Maodong and Zhang, Jiying and Feng, Bin and Zeng, Wenqi and Chen, Dechin and Pan, Zhijun and Li, Yu and Liu, Zijing and Yang, Yi Isaac},
  journal={arXiv preprint arXiv:2504.18367},
  year={2025}
}
```
We would like to appreciate the excellent work of DynamicBind ([official repository](https://github.com/luwei0917/DynamicBind)), which lays a solid foundation for our work.











