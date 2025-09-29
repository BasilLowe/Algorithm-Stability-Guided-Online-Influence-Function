import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as transforms
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
import time
from collections import deque
import math
from sklearn.decomposition import TruncatedSVD
from torch.nn.utils import parameters_to_vector, vector_to_parameters
import warnings
warnings.filterwarnings('ignore')

class StabilityGuidedOnlineIF:
    """
    SG-OIF: Stability-Guided Online Influence Functions
    Based on "Stability-Guided Online Influence Estimation for Reliable Data Quality in Vision"
    """
    
    def __init__(self, 
                 model: nn.Module,
                 device: torch.device,
                 anchor_size: int = 100,
                 low_rank: int = 32,
                 damping: float = 0.01,
                 stability_scale_kappa: float = 1.0,
                 gamma1: float = 1.0,
                 gamma2: float = 0.1,
                 update_period_tr: int = 10,
                 anchor_refresh_period: int = 100,
                 rho_0: float = 0.1,
                 curvature_type: str = "diagonal"):
        """
        Initialize SG-OIF
        
        Args:
            model: PyTorch model
            device: GPU device
            anchor_size: Size of anchor set V
            low_rank: Rank for low-rank subspace acceleration
            damping: Damping parameter λ
            stability_scale_kappa: Stability scaling parameter κ
            gamma1, gamma2: Stability proxy parameters
            update_period_tr: Period for low-rank basis update
            anchor_refresh_period: Period for anchor refresh
            rho_0: Initial inverse step size
            curvature_type: Type of curvature approximation
        """
        self.model = model.to(device)
        self.device = device
        self.anchor_size = anchor_size
        self.low_rank = low_rank
        self.damping = damping
        self.kappa = stability_scale_kappa
        self.gamma1 = gamma1
        self.gamma2 = gamma2
        self.update_period_tr = update_period_tr
        self.anchor_refresh_period = anchor_refresh_period
        self.rho_0 = rho_0
        self.curvature_type = curvature_type
        
        # Get parameter count
        self.param_count = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        # Initialize anchor set and tracking variables
        self.anchors = []  # Anchor set V
        self.anchor_gradients = {}  # g_v for each anchor
        self.phi_v = {}   # IHVP proxies φ_v ≈ H^(-1)g_v
        self.confidence_v = {}  # Confidence weights c_v
        self.residuals_v = {}   # Residuals r_v
        
        # Low-rank subspace for acceleration
        self.Q_r = None  # Low-rank basis
        self.eigenvalues = None
        
        # Stability tracking
        self.step_count = 0
        self.gradient_norms = deque(maxlen=100)  # For stability estimation
        self.curvature_trace = 0.0
        self.stability_history = deque(maxlen=50)
        
        # Curvature approximation
        self.H_t = None  # Current curvature approximation
        self.curvature_momentum = 0.9
        
        # Online influence tracking
        self.influence_scores = {}
        self.anomaly_threshold = 3.0  # For anomaly gating
        
    def initialize_anchors(self, train_dataloader: DataLoader):
        """Initialize anchor set from training data"""
        print("Initializing anchor set...")
        
        # Randomly sample anchor points from training data
        dataset_size = len(train_dataloader.dataset)
        anchor_indices = np.random.choice(dataset_size, size=self.anchor_size, replace=False)
        
        self.anchors = []
        anchor_data = []
        
        # Collect anchor data
        for idx in anchor_indices:
            data, target = train_dataloader.dataset[idx]
            self.anchors.append((data.to(self.device), target.to(self.device)))
            anchor_data.append((data, target, idx))
        
        # Initialize φ_v, confidence weights, and compute initial gradients
        for i, (data, target, orig_idx) in enumerate(anchor_data):
            self.phi_v[i] = torch.zeros(self.param_count, device=self.device)
            self.confidence_v[i] = 0.0
            self.residuals_v[i] = float('inf')
            
            # Compute initial anchor gradient
            anchor_grad = self.compute_gradient(data.to(self.device), target.to(self.device))
            self.anchor_gradients[i] = anchor_grad
            
        print(f"Initialized {len(self.anchors)} anchors")
    
    def compute_gradient(self, data: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute gradient for a single data point"""
        self.model.zero_grad()
        
        if data.dim() == 3:  # Single image without batch dimension
            data = data.unsqueeze(0)
        if target.dim() == 0:  # Single target
            target = target.unsqueeze(0)
            
        output = self.model(data)
        loss = F.cross_entropy(output, target)
        
        grads = torch.autograd.grad(loss, self.model.parameters(), create_graph=False)
        return parameters_to_vector(grads)
    
    def estimate_stability_proxy(self, current_lr: float, weight_decay: float, n_samples: int) -> float:
        """
        Estimate training stability proxy β̃_t
        β̃_t = γ1 * (η_t * Ḡ_t / n) + γ2 * (λ_w / n)
        """
        if len(self.gradient_norms) == 0:
            return 1.0
        
        avg_grad_norm = np.mean(list(self.gradient_norms))
        
        stability_proxy = (self.gamma1 * current_lr * avg_grad_norm / n_samples + 
                          self.gamma2 * weight_decay / n_samples)
        
        self.stability_history.append(stability_proxy)
        return stability_proxy
    
    def update_curvature_approximation(self, batch_data: torch.Tensor, batch_target: torch.Tensor):
        """Update curvature approximation H_t"""
        if self.curvature_type == "diagonal":
            self._update_diagonal_curvature(batch_data, batch_target)
        elif self.curvature_type == "fisher":
            self._update_fisher_curvature(batch_data, batch_target)
        else:
            self._update_diagonal_curvature(batch_data, batch_target)
    
    def _update_diagonal_curvature(self, batch_data: torch.Tensor, batch_target: torch.Tensor):
        """Update diagonal second-moment approximation"""
        self.model.zero_grad()
        output = self.model(batch_data)
        loss = F.cross_entropy(output, batch_target)
        
        grads = torch.autograd.grad(loss, self.model.parameters(), create_graph=False)
        grad_vec = parameters_to_vector(grads)
        
        # Track gradient norm for stability
        grad_norm = torch.norm(grad_vec).item()
        self.gradient_norms.append(grad_norm)
        
        # Update diagonal approximation (exponential moving average)
        grad_squared = grad_vec ** 2
        
        if self.H_t is None:
            self.H_t = grad_squared + self.damping
        else:
            self.H_t = (self.curvature_momentum * self.H_t + 
                       (1 - self.curvature_momentum) * grad_squared + self.damping)
        
        # Update curvature trace for stability calculation
        self.curvature_trace = self.H_t.sum().item() / len(self.H_t)
    
    def _update_fisher_curvature(self, batch_data: torch.Tensor, batch_target: torch.Tensor):
        """Update empirical Fisher information matrix approximation"""
        self.model.zero_grad()
        output = self.model(batch_data)
        
        # Use predicted labels for Fisher information
        predicted = torch.argmax(output, dim=1)
        loss = F.cross_entropy(output, predicted)
        
        grads = torch.autograd.grad(loss, self.model.parameters(), create_graph=False)
        grad_vec = parameters_to_vector(grads)
        
        # Track gradient norm
        grad_norm = torch.norm(grad_vec).item()
        self.gradient_norms.append(grad_norm)
        
        # Update Fisher approximation
        grad_squared = grad_vec ** 2
        
        if self.H_t is None:
            self.H_t = grad_squared + self.damping
        else:
            self.H_t = (self.curvature_momentum * self.H_t + 
                       (1 - self.curvature_momentum) * grad_squared + self.damping)
        
        self.curvature_trace = self.H_t.sum().item() / len(self.H_t)
    
    def update_low_rank_basis(self):
        """Update low-rank basis Q_r using randomized SVD"""
        if self.H_t is None or len(self.anchor_gradients) == 0:
            return
        
        try:
            # Create matrix from anchor gradients for SVD
            grad_matrix = []
            for i in range(len(self.anchors)):
                if i in self.anchor_gradients:
                    grad_matrix.append(self.anchor_gradients[i].cpu().numpy())
            
            if len(grad_matrix) == 0:
                return
                
            grad_matrix = np.array(grad_matrix).T  # Shape: (param_count, num_anchors)
            
            # Apply SVD if we have enough data
            if grad_matrix.shape[1] >= self.low_rank:
                svd = TruncatedSVD(n_components=self.low_rank, random_state=42)
                svd.fit(grad_matrix)
                
                self.Q_r = torch.tensor(svd.components_.T, device=self.device, dtype=torch.float32)
                self.eigenvalues = torch.tensor(svd.singular_values_, device=self.device, dtype=torch.float32)
                
        except Exception as e:
            print(f"Warning: SVD update failed: {e}")
    
    def richardson_iteration(self, anchor_idx: int, rho_t: float) -> torch.Tensor:
        """
        Stochastic Richardson iteration:
        φ_v^(t+1) = φ_v^(t) + ρ_t * (g_v^(t) - H_t * φ_v^(t))
        """
        if anchor_idx not in self.phi_v or anchor_idx not in self.anchor_gradients:
            return torch.zeros(self.param_count, device=self.device)
        
        phi_v = self.phi_v[anchor_idx]
        g_v = self.anchor_gradients[anchor_idx]
        
        # Compute H_t * φ_v (element-wise for diagonal approximation)
        if self.H_t is not None:
            hvp = self.H_t * phi_v
        else:
            hvp = phi_v * self.damping
        
        # Richardson update: φ_v^(t+1) = φ_v^(t) + ρ_t * (g_v - H_t * φ_v^(t))
        residual = g_v - hvp
        phi_v_new = phi_v + rho_t * residual
        
        # Update residual norm for confidence calculation
        self.residuals_v[anchor_idx] = torch.norm(residual).item()
        
        return phi_v_new
    
    def compute_confidence_weights(self, stability_proxy: float, curvature_scale: float):
        """
        Compute confidence weights c_v based on stability and residuals
        τ_t = κ * β̃_t * Γ_t
        c_v = clip(1 - ||r_v|| / τ_t, 0, 1)
        """
        tolerance = self.kappa * stability_proxy * curvature_scale
        
        for anchor_idx in range(len(self.anchors)):
            if anchor_idx in self.residuals_v:
                residual_norm = self.residuals_v[anchor_idx]
                confidence = max(0.0, min(1.0, 1.0 - residual_norm / tolerance))
                self.confidence_v[anchor_idx] = confidence
            else:
                self.confidence_v[anchor_idx] = 0.0
    
    def compute_online_influence(self, data: torch.Tensor, target: torch.Tensor) -> Dict[int, float]:
        """
        Compute online influence scores for a data point
        Î(z_i, v) = -c_v * φ_v^T * g_i
        """
        # Compute gradient for the input data point
        g_i = self.compute_gradient(data, target)
        
        influences = {}
        total_confidence = sum(self.confidence_v.values())
        
        if total_confidence == 0:
            return influences
        
        for anchor_idx in range(len(self.anchors)):
            if anchor_idx in self.phi_v and anchor_idx in self.confidence_v:
                phi_v = self.phi_v[anchor_idx]
                c_v = self.confidence_v[anchor_idx]
                
                # Compute influence: Î(z_i, v) = -c_v * φ_v^T * g_i
                influence = -c_v * torch.dot(phi_v, g_i).item()
                
                # Anomaly gating: suppress unreliable large scores
                if abs(influence) > self.anomaly_threshold and c_v < 0.5:
                    influence *= 0.1  # Suppress low-confidence large scores
                
                influences[anchor_idx] = influence
        
        return influences
    
    def aggregate_influences(self, influences: Dict[int, float]) -> float:
        """
        Aggregate influences across anchors with stability-aware weights
        Î(z_i) = Σ_v w_v * Î(z_i, v), where w_v = c_v / Σ_u c_u
        """
        if not influences:
            return 0.0
        
        total_confidence = sum(self.confidence_v[idx] for idx in influences.keys() 
                              if idx in self.confidence_v)
        
        if total_confidence == 0:
            return 0.0
        
        weighted_influence = 0.0
        for anchor_idx, influence in influences.items():
            if anchor_idx in self.confidence_v:
                weight = self.confidence_v[anchor_idx] / total_confidence
                weighted_influence += weight * influence
        
        return weighted_influence
    
    def online_training_step(self, batch_data: torch.Tensor, batch_target: torch.Tensor,
                           current_lr: float, weight_decay: float, optimizer) -> Dict:
        """
        Perform one online training step with influence computation
        """
        self.step_count += 1
        batch_size = batch_data.shape[0]
        
        # Update curvature approximation
        self.update_curvature_approximation(batch_data, batch_target)
        
        # Estimate stability proxy
        stability_proxy = self.estimate_stability_proxy(current_lr, weight_decay, batch_size)
        curvature_scale = self.curvature_trace
        
        # Update low-rank basis periodically
        if self.step_count % self.update_period_tr == 0:
            self.update_low_rank_basis()
        
        # Compute adaptive inverse step size
        T = 1000  # Total expected steps (adjust based on your training)
        rho_t = self.rho_0 / math.sqrt(1 + self.step_count / T)
        
        # Update IHVP proxies for each anchor using Richardson iteration
        for anchor_idx in range(len(self.anchors)):
            self.phi_v[anchor_idx] = self.richardson_iteration(anchor_idx, rho_t)
        
        # Compute confidence weights
        self.compute_confidence_weights(stability_proxy, curvature_scale)
        
        # Compute influences for current batch
        batch_influences = []
        for i in range(batch_size):
            data_point = batch_data[i]
            target_point = batch_target[i]
            
            influences = self.compute_online_influence(data_point, target_point)
            aggregated_influence = self.aggregate_influences(influences)
            batch_influences.append({
                'individual_influences': influences,
                'aggregated_influence': aggregated_influence,
                'data_idx': i
            })
        
        # Refresh anchors periodically
        if self.step_count % self.anchor_refresh_period == 0:
            self.refresh_anchors_if_needed()
        
        # Regular training step
        optimizer.zero_grad()
        output = self.model(batch_data)
        loss = F.cross_entropy(output, batch_target)
        loss.backward()
        optimizer.step()
        
        return {
            'step': self.step_count,
            'loss': loss.item(),
            'stability_proxy': stability_proxy,
            'curvature_scale': curvature_scale,
            'avg_confidence': np.mean(list(self.confidence_v.values())),
            'batch_influences': batch_influences,
            'tolerance': self.kappa * stability_proxy * curvature_scale
        }
    
    def refresh_anchors_if_needed(self):
        """Refresh anchors if their coherence is too low"""
        if len(self.phi_v) < 2:
            return
        
        # Compute coherence via minimum eigenvalue of normalized Gram matrix
        phi_matrix = []
        for i in range(len(self.anchors)):
            if i in self.phi_v:
                phi_normalized = F.normalize(self.phi_v[i].unsqueeze(0), dim=1)
                phi_matrix.append(phi_normalized)
        
        if len(phi_matrix) >= 2:
            phi_matrix = torch.cat(phi_matrix, dim=0)  # Shape: (num_anchors, param_count)
            gram_matrix = torch.mm(phi_matrix, phi_matrix.t())
            
            try:
                eigenvals = torch.linalg.eigvals(gram_matrix).real
                min_eigenval = torch.min(eigenvals).item()
                
                # If minimum eigenvalue is too small, refresh some anchors
                if min_eigenval < 0.1:
                    print(f"Refreshing anchors due to low coherence: {min_eigenval:.4f}")
                    # Refresh 20% of anchors
                    num_refresh = max(1, len(self.anchors) // 5)
                    refresh_indices = np.random.choice(len(self.anchors), num_refresh, replace=False)
                    
                    for idx in refresh_indices:
                        self.phi_v[idx] = torch.zeros(self.param_count, device=self.device)
                        self.confidence_v[idx] = 0.0
                        self.residuals_v[idx] = float('inf')
                        
            except Exception as e:
                print(f"Warning: Coherence check failed: {e}")
    
    def detect_mislabeled_samples(self, dataloader: DataLoader, threshold_percentile: float = 95) -> List[int]:
        """
        Detect mislabeled samples using influence scores
        Returns indices of potentially mislabeled samples
        """
        self.model.eval()
        all_influences = []
        sample_indices = []
        
        print("Computing influences for mislabel detection...")
        
        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(dataloader):
                data, target = data.to(self.device), target.to(self.device)
                
                for i in range(data.shape[0]):
                    influences = self.compute_online_influence(data[i], target[i])
                    aggregated_influence = self.aggregate_influences(influences)
                    
                    all_influences.append(aggregated_influence)
                    sample_indices.append(batch_idx * dataloader.batch_size + i)
        
        # Find samples with influence scores above threshold
        threshold = np.percentile(np.abs(all_influences), threshold_percentile)
        mislabeled_indices = []
        
        for i, influence in enumerate(all_influences):
            if abs(influence) > threshold:
                mislabeled_indices.append(sample_indices[i])
        
        print(f"Detected {len(mislabeled_indices)} potentially mislabeled samples")
        return mislabeled_indices
    
    def get_most_influential_samples(self, dataloader: DataLoader, k: int = 10) -> List[Tuple[int, float]]:
        """
        Get k most influential samples from the dataset
        Returns list of (sample_index, influence_score) tuples
        """
        self.model.eval()
        influences_with_indices = []
        
        print(f"Computing influences for {len(dataloader.dataset)} samples...")
        
        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(dataloader):
                data, target = data.to(self.device), target.to(self.device)
                
                for i in range(data.shape[0]):
                    influences = self.compute_online_influence(data[i], target[i])
                    aggregated_influence = self.aggregate_influences(influences)
                    
                    sample_idx = batch_idx * dataloader.batch_size + i
                    influences_with_indices.append((sample_idx, aggregated_influence))
        
        # Sort by absolute influence and return top k
        influences_with_indices.sort(key=lambda x: abs(x[1]), reverse=True)
        return influences_with_indices[:k]

# ResNet model for CIFAR experiments
class ResNetCIFAR(nn.Module):
    """Simple ResNet for CIFAR-10/100"""
    
    def __init__(self, num_classes=10):
        super(ResNetCIFAR, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)
        
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

# Utility functions for CIFAR experiments
def add_label_noise(dataset, noise_rate=0.2, noise_type='symmetric'):
    """Add label noise to dataset"""
    if noise_type == 'symmetric':
        # Symmetric noise: randomly flip labels
        num_samples = len(dataset)
        num_noisy = int(noise_rate * num_samples)
        noisy_indices = np.random.choice(num_samples, num_noisy, replace=False)
        
        for idx in noisy_indices:
            data, target = dataset[idx]
            # Randomly assign new label
            num_classes = len(set([dataset[i][1] for i in range(min(1000, len(dataset)))]))
            new_target = np.random.randint(0, num_classes)
            dataset.targets[idx] = new_target
            
    elif noise_type == 'asymmetric':
        # Asymmetric noise: specific label flips (e.g., truck -> automobile)
        num_samples = len(dataset)
        num_noisy = int(noise_rate * num_samples)
        
        # Define asymmetric flips for CIFAR-10
        flip_map = {9: 1, 2: 0, 3: 5, 5: 3, 4: 7}  # truck->auto, bird->plane, etc.
        
        noisy_count = 0
        for idx in range(num_samples):
            if noisy_count >= num_noisy:
                break
            data, target = dataset[idx]
            if target in flip_map and np.random.random() < noise_rate:
                dataset.targets[idx] = flip_map[target]
                noisy_count += 1
    
    return dataset

def create_cifar_dataloaders(dataset_name='cifar10', batch_size=128, noise_rate=0.0, noise_type='symmetric'):
    """Create CIFAR dataloaders with optional label noise"""
    
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    if dataset_name == 'cifar10':
        train_dataset = torchvision.datasets.CIFAR10(
            root='./data', train=True, download=True, transform=transform_train)
        test_dataset = torchvision.datasets.CIFAR10(
            root='./data', train=False, download=True, transform=transform_test)
        num_classes = 10
    else:  # cifar100
        train_dataset = torchvision.datasets.CIFAR100(
            root='./data', train=True, download=True, transform=transform_train)
        test_dataset = torchvision.datasets.CIFAR100(
            root='./data', train=False, download=True, transform=transform_test)
        num_classes = 100
    
    # Add label noise if specified
    if noise_rate > 0:
        train_dataset = add_label_noise(train_dataset, noise_rate, noise_type)
        print(f"Added {noise_type} noise with rate {noise_rate}")
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return train_loader, test_loader, num_classes

# Main training loop with SG-OIF
def train_with_sgoif(model, train_loader, test_loader, device, epochs=200, lr=0.1, weight_decay=5e-4):
    """Train model with SG-OIF influence tracking"""
    
    # Initialize SG-OIF
    sgoif = StabilityGuidedOnlineIF(
        model=model,
        device=device,
        anchor_size=100,
        low_rank=32,
        damping=0.01,
        stability_scale_kappa=1.0,
        gamma1=1.0,
        gamma2=0.1,
        curvature_type="diagonal"
    )
    
    # Initialize anchors
    sgoif.initialize_anchors(train_loader)
    
    # Setup optimizer and scheduler
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[100, 150], gamma=0.1)
    
    # Training loop
    model.train()
    training_stats = []
    
    for epoch in range(epochs):
        epoch_stats = {
            'epoch': epoch,
            'train_loss': 0.0,
            'train_acc': 0.0,
            'stability_proxy': 0.0,
            'avg_confidence': 0.0,
            'influential_samples': []
        }
        
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            # SG-OIF online training step
            current_lr = optimizer.param_groups[0]['lr']
            step_info = sgoif.online_training_step(data, target, current_lr, weight_decay, optimizer)
            
            # Track statistics
            epoch_stats['train_loss'] += step_info['loss']
            epoch_stats['stability_proxy'] += step_info['stability_proxy']
            epoch_stats['avg_confidence'] += step_info['avg_confidence']
            
            # Compute accuracy
            with
