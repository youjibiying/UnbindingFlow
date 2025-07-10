import torch
import torch.nn as nn

class Metadynamics:
    def __init__(self, W, delta_sigma):
        # TO DO: force scale? position scale? 以及 i 应该是针对一个ligand 的force 和 position
        self.W = W
        self.delta_sigma = delta_sigma
        self.history = []  # 存储历史缩放坐标σ的列表

    def apply_bias_force(self, current_sigma, force=None):

        bias_force = torch.zeros_like(current_sigma)
        
        # 遍历所有历史高斯中心
        for sigma_t_prime in self.history:
            # 与历史坐标的差异
            delta = current_sigma - sigma_t_prime
            
            # 计算多维高斯项的值
            exponent = -torch.sum(delta**2) / (2 * self.delta_sigma**2)
            gaussian = self.W * torch.exp(exponent)
            
            # 计算高斯势的梯度（解析导数）
            gradient = (-delta / self.delta_sigma**2) * gaussian
            bias_force += gradient

        self.history.append(current_sigma.clone())
        if force is not None:
            return force - bias_force
        return -bias_force

    def reset_history(self):
        """清除历史记录"""
        self.history = []