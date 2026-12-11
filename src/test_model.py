import torch

from model import GlagoliticaCNN


model = GlagoliticaCNN(num_classes=10)

x = torch.randn(16, 1, 64, 64)

output = model(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)

print("\nModel architecture:")
print(model)

parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print(f"\nTrainable parameters: {parameters:,}")

predictions = output.argmax(dim=1)

print("\nPredicted classes:", predictions.tolist())
