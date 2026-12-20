import matplotlib.pyplot as plt
import torch


x = torch.arange(1.0, 11.0)
y = 3 * x + 5
epochs = 1000


def run_manual_gd(learning_rate, double_update=False):
    weight = torch.tensor(1.0, requires_grad=True)
    bias = torch.tensor(0.0, requires_grad=True)
    losses = []

    for _ in range(epochs):
        prediction = weight * x + bias
        loss = ((prediction - y) ** 2).mean()
        loss.backward()
        losses.append(loss.item())

        with torch.no_grad():
            weight -= learning_rate * weight.grad
            bias -= learning_rate * bias.grad
            if double_update:
                weight -= learning_rate * weight.grad
                bias -= learning_rate * bias.grad

        weight.grad.zero_()
        bias.grad.zero_()

    return losses, weight, bias


def run_sgd(learning_rate):
    weight = torch.tensor(1.0, requires_grad=True)
    bias = torch.tensor(0.0, requires_grad=True)
    optimizer = torch.optim.SGD([weight, bias], lr=learning_rate)
    losses = []

    for _ in range(epochs):
        optimizer.zero_grad()
        prediction = weight * x + bias
        loss = ((prediction - y) ** 2).mean()
        loss.backward()
        losses.append(loss.item())
        optimizer.step()

    return losses, weight, bias


experiments = {
    "Manual 0.012": run_manual_gd(0.012),
    "SGD 0.012": run_sgd(0.012),
    "Double update (bug)": run_manual_gd(0.012, double_update=True),
    "SGD 0.024": run_sgd(0.024),
}

for name, (_, weight, bias) in experiments.items():
    final_mse = ((weight * x + bias - y) ** 2).mean().item()
    print(f"{name}: final MSE = {final_mse:.4e}")

plt.figure(figsize=(9, 6))
for name, (losses, _, _) in experiments.items():
    plt.plot(losses, label=name)

plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("MSE (log scale)")
plt.legend()
plt.tight_layout()
plt.savefig("loss_curves.png", dpi=150)
plt.show()
