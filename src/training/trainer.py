"""
Training Module for Deep Neural Networks
Based on thesis Section 3.7 - Model Development Strategy

Implements two training regimens:
1. Standard Training - Cross-Entropy Loss with SGD
2. Adversarial Training - PGD-based robust training

The adversarial training produces models with smoother decision boundaries,
which are hypothesized to be more amenable to formal verification.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Optional, Callable, Tuple
import time
from tqdm import tqdm
import numpy as np


class PGDAttack:
    """
    Projected Gradient Descent (PGD) Attack for Adversarial Training.

    Generates adversarial examples by iteratively perturbing inputs
    within an L-infinity epsilon ball.

    Reference: Madry et al., "Towards Deep Learning Models Resistant to Adversarial Attacks"
    """

    def __init__(
        self,
        model: nn.Module,
        epsilon: float = 0.3,
        alpha: float = 0.01,
        num_steps: int = 40,
        random_start: bool = True,
    ):
        self.model = model
        self.epsilon = epsilon
        self.alpha = alpha
        self.num_steps = num_steps
        self.random_start = random_start
        self.loss_fn = nn.CrossEntropyLoss()

    def generate(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        """
        Generate adversarial examples using PGD.

        Args:
            x: Clean input images
            y: True labels

        Returns:
            Adversarial examples within epsilon-ball of x
        """
        x_adv = x.clone().detach()

        if self.random_start:
            # Start from random point within epsilon ball
            x_adv = x_adv + torch.empty_like(x_adv).uniform_(-self.epsilon, self.epsilon)
            x_adv = torch.clamp(x_adv, 0.0, 1.0)

        for _ in range(self.num_steps):
            x_adv.requires_grad = True

            outputs = self.model(x_adv)
            loss = self.loss_fn(outputs, y)

            self.model.zero_grad()
            loss.backward()

            # Gradient ascent step (maximize loss)
            with torch.no_grad():
                x_adv = x_adv + self.alpha * x_adv.grad.sign()
                # Project back to epsilon ball around original input
                perturbation = torch.clamp(x_adv - x, -self.epsilon, self.epsilon)
                x_adv = torch.clamp(x + perturbation, 0.0, 1.0)

        return x_adv.detach()


class Trainer:
    """
    Neural Network Trainer with standard and adversarial training modes.
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        config: Dict,
    ):
        self.model = model.to(device)
        self.device = device
        self.config = config

        # Training parameters
        train_config = config.get("training", {}).get("standard", {})
        self.epochs = train_config.get("epochs", 20)
        self.lr = train_config.get("learning_rate", 0.01)
        self.momentum = train_config.get("momentum", 0.9)
        self.weight_decay = train_config.get("weight_decay", 0.0001)

        # Setup optimizer and loss
        self.optimizer = optim.SGD(
            self.model.parameters(),
            lr=self.lr,
            momentum=self.momentum,
            weight_decay=self.weight_decay,
        )
        self.criterion = nn.CrossEntropyLoss()

        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=10, gamma=0.1)

        # Training history
        self.history = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "epoch_time": [],
        }

    def train_epoch(
        self,
        train_loader: DataLoader,
        adversarial: bool = False,
        pgd_attack: Optional[PGDAttack] = None,
    ) -> Tuple[float, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc="Training", leave=False)
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(self.device), target.to(self.device)

            # Generate adversarial examples if in adversarial training mode
            if adversarial and pgd_attack is not None:
                data = pgd_attack.generate(data, target)

            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

            pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{100.*correct/total:.2f}%"})

        return total_loss / len(train_loader), 100.0 * correct / total

    @torch.no_grad()
    def evaluate(
        self,
        val_loader: DataLoader,
        adversarial: bool = False,
        pgd_attack: Optional[PGDAttack] = None,
    ) -> Tuple[float, float]:
        """Evaluate model on validation set."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        for data, target in tqdm(val_loader, desc="Evaluating", leave=False):
            data, target = data.to(self.device), target.to(self.device)

            # Test on adversarial examples if specified
            if adversarial and pgd_attack is not None:
                # Need to enable gradients for attack
                with torch.enable_grad():
                    data = pgd_attack.generate(data, target)

            output = self.model(data)
            loss = self.criterion(output, target)

            total_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

        return total_loss / len(val_loader), 100.0 * correct / total

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: Optional[int] = None,
        adversarial: bool = False,
        verbose: bool = True,
    ) -> Dict:
        """
        Full training loop.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Number of epochs (overrides config)
            adversarial: If True, use adversarial training with PGD
            verbose: Print progress

        Returns:
            Training history dictionary
        """
        if epochs is not None:
            self.epochs = epochs

        # Setup PGD attack for adversarial training
        pgd_attack = None
        if adversarial:
            adv_config = self.config.get("training", {}).get("adversarial", {}).get("pgd", {})
            pgd_attack = PGDAttack(
                self.model,
                epsilon=adv_config.get("epsilon", 0.3),
                alpha=adv_config.get("alpha", 0.01),
                num_steps=adv_config.get("num_steps", 40),
            )

        best_val_acc = 0.0
        best_model_state = None

        for epoch in range(1, self.epochs + 1):
            start_time = time.time()

            # Training
            train_loss, train_acc = self.train_epoch(train_loader, adversarial, pgd_attack)

            # Validation
            val_loss, val_acc = self.evaluate(val_loader)

            # Also evaluate adversarial accuracy if training adversarially
            adv_val_acc = None
            if adversarial:
                _, adv_val_acc = self.evaluate(val_loader, adversarial=True, pgd_attack=pgd_attack)

            epoch_time = time.time() - start_time

            # Update learning rate
            self.scheduler.step()

            # Save history
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            self.history["epoch_time"].append(epoch_time)

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_state = self.model.state_dict().copy()

            if verbose:
                msg = (
                    f"Epoch {epoch}/{self.epochs} | "
                    f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
                    f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%"
                )
                if adv_val_acc is not None:
                    msg += f" | Adv Val Acc: {adv_val_acc:.2f}%"
                msg += f" | Time: {epoch_time:.1f}s"
                print(msg)

        # Restore best model
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)

        self.history["best_val_acc"] = best_val_acc
        return self.history


def empirical_robustness_test(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    epsilon: float = 0.3,
    num_steps: int = 20,
) -> Dict:
    """
    Test empirical robustness using PGD attack.

    This provides a lower bound on the model's adversarial vulnerability,
    which can be compared with formal verification results.

    Returns:
        Dictionary with clean accuracy, adversarial accuracy, and attack success rate
    """
    model.eval()
    pgd = PGDAttack(model, epsilon=epsilon, num_steps=num_steps)

    clean_correct = 0
    adv_correct = 0
    total = 0

    for data, target in tqdm(test_loader, desc="Robustness Test"):
        data, target = data.to(device), target.to(device)

        # Clean accuracy
        with torch.no_grad():
            clean_output = model(data)
            clean_pred = clean_output.argmax(dim=1)
            clean_correct += clean_pred.eq(target).sum().item()

        # Adversarial accuracy
        adv_data = pgd.generate(data, target)
        with torch.no_grad():
            adv_output = model(adv_data)
            adv_pred = adv_output.argmax(dim=1)
            adv_correct += adv_pred.eq(target).sum().item()

        total += target.size(0)

    clean_acc = 100.0 * clean_correct / total
    adv_acc = 100.0 * adv_correct / total
    attack_success = 100.0 - adv_acc

    return {
        "clean_accuracy": clean_acc,
        "adversarial_accuracy": adv_acc,
        "attack_success_rate": attack_success,
        "epsilon": epsilon,
        "num_steps": num_steps,
    }
