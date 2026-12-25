import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from models.mammoth import MammothProjection


def _build_projection(
    input_dim: int,
    hidden_dim1: int,
    projection_type: str = "linear",
    mammoth_kwargs: dict | None = None,
) -> nn.Module:
    if projection_type == "linear":
        return nn.Linear(input_dim, hidden_dim1)
    if projection_type == "mammoth":
        kwargs = mammoth_kwargs or {}
        return MammothProjection(input_dim=input_dim, output_dim=hidden_dim1, **kwargs)
    raise ValueError(
        f"Unsupported projection_type '{projection_type}'. Expected 'linear' or 'mammoth'."
    )


# Regular Attention Model
class AttentionModel(nn.Module):
    def __init__(
        self,
        input_dim=4096,
        hidden_dim1=512,
        hidden_dim2=256,
        dropout_rate=0.25,
        classes=1,
        projection_type="linear",
        mammoth_kwargs=None,
    ):
        super(AttentionModel, self).__init__()
        self.projection_type = projection_type
        self.fc_linear = _build_projection(
            input_dim, hidden_dim1, projection_type=projection_type, mammoth_kwargs=mammoth_kwargs
        )
        self.relu_activation = nn.ReLU()
        self.attention = nn.Linear(hidden_dim1, hidden_dim2)
        self.attention_c = nn.Linear(hidden_dim2, classes)
        self.dropout = nn.Dropout(dropout_rate)
        self.tanh = nn.Tanh()
        
    def forward(self, x):
        x = self.fc_linear(x)
        # print(f"first linear layer: {x.shape} ")
        x = self.relu_activation(x)
        x = self.dropout(x)
        A = self.tanh(self.attention(x))
        A = self.dropout(A)
        Y_prob = self.attention_c(A)
        return Y_prob, x

# Gated Attention Model
class GatedAttentionModel(nn.Module):
    def __init__(
        self,
        input_dim=4096,
        hidden_dim1=512,
        hidden_dim2=256,
        dropout_rate=0.25,
        classes=1,
        projection_type="linear",
        mammoth_kwargs=None,
    ):
        super(GatedAttentionModel, self).__init__()
        self.projection_type = projection_type
        self.fc_linear = _build_projection(
            input_dim, hidden_dim1, projection_type=projection_type, mammoth_kwargs=mammoth_kwargs
        )
        self.relu_activation = nn.ReLU()
        self.attention = nn.Linear(hidden_dim1, hidden_dim2)
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()
        self.attention_c = nn.Linear(hidden_dim2, classes)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):

        # print("Gated Attention")
        # print(f"original input: {x.shape}")
        x = self.fc_linear(x)
        # print(f"first linear layer: {x.shape} ")
        x = self.relu_activation(x)
        x = self.dropout(x)
        # print(f"after relu and dropout layer: {x.shape} ")
        A = self.sigmoid(self.attention(x))
        # print(f" sigmoid layer after linear layer: {A.shape}")
        A = self.dropout(A)
        B = self.tanh(self.attention(x))
        # print(f" tanh layer after linear layer: {B.shape}")
        B = self.dropout(B)
        # final attention scores
        Y_prob = self.attention_c(A.mul(B))
        # print(f" final attention scores shape : {Y_prob.shape}")
        return Y_prob, x
