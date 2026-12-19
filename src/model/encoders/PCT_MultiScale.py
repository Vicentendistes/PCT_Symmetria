import torch
import torch.nn as nn
import torch.nn.functional as F
from src.model.encoders.PCT import OA
from src.model.encoders.pooling import build_weighted_pooling, global_pool, validate_pooling
from src.model.encoders.types import EncoderOutput

class PCT_MultiScale(nn.Module):
    """
    PCT Encoder con Visión Multi-Escala.
    Concatena la salida de TODAS las capas de Offset-Attention antes del pooling
    para no perder detalles geométricos de bajo nivel.
    """
    def __init__(self, input_channels=3, hidden_dim=128, num_oa_layers=4, pooling: str = "weighted"):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.pooling = validate_pooling(pooling)
        self.num_oa_layers = num_oa_layers

        self.conv1 = nn.Conv1d(input_channels, 64, kernel_size=1)
        self.conv2 = nn.Conv1d(64, hidden_dim, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        
        self.oa_layers = nn.ModuleList([OA(hidden_dim) for _ in range(num_oa_layers)])
        
        # OJO AQUÍ: El Pooling ahora recibe un tensor mucho más gordo
        # Si hidden_dim=128 y num_oa_layers=4, recibirá 128 * 4 = 512 canales
        self.concat_dim = hidden_dim * num_oa_layers
        self.sw_pooling = build_weighted_pooling(self.pooling, self.concat_dim)
        self.point_dim = self.concat_dim
        self.global_dim = self.concat_dim
        self.output_dim = self.concat_dim * 2

    def encode(self, x: torch.Tensor) -> EncoderOutput:
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))

        oa_outputs = []
        for oa in self.oa_layers:
            x = oa(x)
            oa_outputs.append(x)

        point_features = torch.cat(oa_outputs, dim=1)
        global_feature = global_pool(point_features, self.pooling, self.sw_pooling)
        return EncoderOutput(
            point_features=point_features,
            global_feature=global_feature,
        )

    def forward(self, x):
        return self.encode(x).get_dense_features()