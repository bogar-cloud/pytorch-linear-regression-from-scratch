w = torch.tensor(1., requires_grad=True)
b = torch.tensor(0., requires_grad=True)

optimizer = torch.optim.SGD([w, b], lr=0.024)

epochs = 1000

for epoch in range(epochs):

    prediction = w * x + b
    loss = ((prediction - y) ** 2).mean()

    loss.backward()

    optimizer.step()
    optimizer.zero_grad()

    if epoch % 100 == 0:
        print(epoch, loss.item())
    
with torch.no_grad():
    prediction = w * x + b
    loss = ((prediction - y) ** 2).mean()

print("Weight:", w)
print("Bias:", b)
print("Loss:", loss)
