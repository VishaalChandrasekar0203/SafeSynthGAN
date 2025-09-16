import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print(torch.__version__, np.__version__, pd.__version__)

# GAN model parameters
BATCH_SIZE = 128
LATENT_DIM = 100
EPOCHS = 100
LR = 0.0002
FAIRNESS_LAMBDA = 0.1
PRIVACY_LAMBDA = 0.1
LABEL_DIM = 2
data_dim = 10

# GAN classes (Generator, Critic) and helper function
class Generator(nn.Module):
    def __init__(self, latent_dim, label_dim, data_dim):
        super().__init__()
        self.label_emb = nn.Embedding(label_dim, latent_dim)
        self.model = nn.Sequential(
            nn.Linear(latent_dim*2, 128),
            nn.ReLU(),
            nn.Linear(128, data_dim)
        )
    def forward(self, z, labels):
        label_input = self.label_emb(labels)
        x = torch.cat([z, label_input], dim=1)
        return self.model(x)

class Critic(nn.Module):
    def __init__(self, label_dim, data_dim):
        super().__init__()
        self.label_emb = nn.Embedding(label_dim, data_dim)
        self.model = nn.Sequential(
            nn.Linear(data_dim*2, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
    def forward(self, x, labels):
        label_input = self.label_emb(labels)
        x = torch.cat([x, label_input], dim=1)
        return self.model(x)

def compute_gradient_penalty(critic, real, fake, label):
    alpha = torch.rand(real.size(0), 1)
    interpolates = alpha * real + (1-alpha) * fake
    interpolates.requires_grad_(True)
    d_interpolates = critic(interpolates, label)
    grads = torch.autograd.grad(outputs=d_interpolates, inputs=interpolates,
                                grad_outputs=torch.ones_like(d_interpolates), create_graph=True, retain_graph=True)[0]
    gp = ((grads.norm(2, dim=1) - 1) ** 2).mean()
    return gp

device = 'cuda' if torch.cuda.is_available() else 'cpu'

G = Generator(LATENT_DIM, LABEL_DIM, data_dim).to(device)
D = Critic(LABEL_DIM, data_dim).to(device)
g_optimizer = optim.Adam(G.parameters(), lr=LR)
d_optimizer = optim.Adam(D.parameters(), lr=LR)

# Streamlit App

st.title("Adversarial-Aware Synthetic Data Generator & Dashboard")

uploaded_file = st.file_uploader("Upload CSV test data", type=["csv"])
epoch_slider = st.slider("Epochs for Training", 10, 500, 100, step=10)

if uploaded_file is not None:
    st.write(f"### Uploaded file: {uploaded_file.name}")
    input_df = pd.read_csv(uploaded_file)
    st.write(input_df.head())

    real_data = input_df.select_dtypes(include=[np.number]).values
    num_real = real_data.shape[0]

    if num_real < BATCH_SIZE:
        batch_size = num_real
    else:
        batch_size = BATCH_SIZE

    labels = np.random.randint(0, LABEL_DIM, num_real)
    real_tensor = torch.tensor(real_data, dtype=torch.float32)
    label_tensor = torch.tensor(labels, dtype=torch.long)

    dataset = TensorDataset(real_tensor, label_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Training Loop
    EPOCHS = epoch_slider
    for epoch in range(EPOCHS):
        for real, label in loader:
            bs = real.size(0)
            real, label = real.to(device), label.to(device)
            z = torch.randn(bs, LATENT_DIM).to(device)
            fake = G(z, label)

            d_real = D(real, label)
            d_fake = D(fake.detach(), label)
            gp = compute_gradient_penalty(D, real, fake.detach(), label)
            d_loss = -(d_real.mean() - d_fake.mean()) + 10 * gp

            d_optimizer.zero_grad()
            d_loss.backward()
            d_optimizer.step()

            if epoch % 5 == 0:
                z = torch.randn(bs, LATENT_DIM).to(device)
                fake = G(z, label)
                g_fake = D(fake, label)
                fairness_loss = FAIRNESS_LAMBDA * torch.abs(fake[label==0].mean() - fake[label==1].mean())
                privacy_loss = PRIVACY_LAMBDA * torch.abs(fake.mean() - real.mean())
                g_loss = -g_fake.mean() + fairness_loss + privacy_loss

                g_optimizer.zero_grad()
                g_loss.backward()
                g_optimizer.step()

        if epoch % 50 == 0:
            st.write(f"Epoch [{epoch}] - Critic Loss: {d_loss.item():.4f} | Generator Loss: {g_loss.item():.4f}")

    # Generate Synthetic Samples
    z = torch.randn(50, LATENT_DIM).to(device)
    sample_labels = torch.randint(0, LABEL_DIM, (50,)).to(device)
    synthetic_samples = G(z, sample_labels).detach().cpu().numpy()

    st.subheader("Synthetic Samples Preview")
    st.write(pd.DataFrame(synthetic_samples, columns=[f"feature_{i}" for i in range(data_dim)]).head())

    # Visualize Distributions of Synthetic Data features
    st.subheader("Feature Distribution Histograms")
    df_synth = pd.DataFrame(synthetic_samples, columns=[f"feature_{i}" for i in range(data_dim)])

    fig, ax = plt.subplots(figsize=(12, 6))
    df_synth.hist(ax=ax, bins=20)
    st.pyplot(fig)

    # Bias Audit Example Plot
    st.subheader("Bias Audit: Mean Feature Value by Label")
    mean_0 = df_synth.loc[sample_labels.cpu().numpy() == 0].mean().mean()
    mean_1 = df_synth.loc[sample_labels.cpu().numpy() == 1].mean().mean()
    bias_df = pd.DataFrame({"Label": ["0", "1"], "Mean Feature Value": [mean_0, mean_1]})

    st.bar_chart(bias_df.set_index("Label"))

    # Placeholder for Automation/Agents integration:
    st.info("Automation and agent integration (Strands, AWS Lambda) to be added separately in deployment pipelines.")

else:
    st.info("Please upload a CSV file with numeric data to start training and synthetic data generation.")
