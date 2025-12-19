# models/phase2_localizer.py
import torch
import torch.nn as nn
from transformers import AutoModel


class Phase2Localizer(nn.Module):
    """
    Predicts:
      - start_time (regression)
      - end_time   (regression)
      - confidence (logit for anomaly vs normal)
    """

    def __init__(self, text_model: str = "distilbert-base-uncased"):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(text_model)
        hidden = self.encoder.config.hidden_size

        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, 3),  # start, end, conf_logit
        )

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0]  # [B, H]
        pred = self.head(cls)              # [B, 3]
        return pred
