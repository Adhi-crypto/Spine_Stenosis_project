import matplotlib.pyplot as plt

# Simulated loss values (you can tweak these to match what you observed)
epochs = list(range(1, 11))
train_loss = [0.75, 0.66, 0.61, 0.58, 0.53, 0.49, 0.46, 0.44, 0.43, 0.4365]
val_loss   = [0.78, 0.70, 0.65, 0.62, 0.60, 0.55, 0.51, 0.49, 0.47, 0.45]

# Plotting
plt.figure(figsize=(8, 5))
plt.plot(epochs, train_loss, marker='o', label='Training Loss', color='blue')
plt.plot(epochs, val_loss, marker='o', label='Validation Loss', color='red')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training and Validation Loss over Epochs')
plt.legend()
plt.grid(True)
plt.tight_layout()

# Save the figure
plt.savefig('loss_plot.png')
plt.show()
