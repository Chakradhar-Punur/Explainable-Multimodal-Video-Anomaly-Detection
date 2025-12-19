# models/text_encoder.py

import torch
from torch import nn
from transformers import DistilBertTokenizerFast, DistilBertModel


class DistilBertTextEncoder(nn.Module):
    """
    Wraps DistilBERT to produce:
      - token embeddings: (B, L, H)
      - sentence embedding: (B, H) using [CLS]/first token
      - attention mask
    """

    def __init__(self, model_name: str = "distilbert-base-uncased", max_length: int = 64):
        super().__init__()
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(model_name)
        self.bert = DistilBertModel.from_pretrained(model_name)
        self.hidden_size = self.bert.config.hidden_size
        self.max_length = max_length

    def forward(self, texts):
        """
        texts: list[str] length B
        returns:
          token_embeds: (B, L, H)
          sent_embeds: (B, H)
          attention_mask: (B, L)
        """
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(self.bert.device)
        attention_mask = enc["attention_mask"].to(self.bert.device)

        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        token_embeds = out.last_hidden_state        # (B, L, H)
        sent_embeds = token_embeds[:, 0]            # use first token as sentence embedding

        return token_embeds, sent_embeds, attention_mask
