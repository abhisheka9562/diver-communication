import torch.nn as nn

class GestureTransformer(nn.Module):
    def __init__(self, input_dim=2048, num_classes=10):
        super().__init__()
        self.fc_in = nn.Linear(input_dim, 512)
        encoder_layer = nn.TransformerEncoderLayer(d_model=512, nhead=8)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.fc_out = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.fc_in(x)
        x = x.unsqueeze(0)  # sequence length = 1
        x = self.transformer(x)
        x = x.squeeze(0)
        return self.fc_out(x)
