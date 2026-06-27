from typing import List, Tuple

import torch
import torch.nn as nn
from torchvision import models


def _get_resnet(resnet_name: str, pretrained: bool):
    resnet_name = resnet_name.lower()
    if resnet_name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        net = models.resnet18(weights=weights)
        out_dim = net.fc.in_features
    elif resnet_name == "resnet34":
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        net = models.resnet34(weights=weights)
        out_dim = net.fc.in_features
    elif resnet_name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        net = models.resnet50(weights=weights)
        out_dim = net.fc.in_features
    else:
        raise ValueError("resnet_name must be one of: resnet18, resnet34, resnet50")
    return net, out_dim


class EncoderCNN(nn.Module):
    """CNN encoder for baseline model: image -> global visual feature."""

    def __init__(self, embed_size: int = 256, resnet_name: str = "resnet50", pretrained: bool = False, fine_tune: bool = False):
        super().__init__()
        resnet, out_dim = _get_resnet(resnet_name, pretrained)
        modules = list(resnet.children())[:-1]
        self.cnn = nn.Sequential(*modules)
        self.fc = nn.Linear(out_dim, embed_size)
        self.bn = nn.BatchNorm1d(embed_size)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=0.3)
        self.set_fine_tune(fine_tune)

    def set_fine_tune(self, fine_tune: bool):
        for p in self.cnn.parameters():
            p.requires_grad = fine_tune

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        with torch.set_grad_enabled(any(p.requires_grad for p in self.cnn.parameters())):
            features = self.cnn(images).flatten(1)
        features = self.dropout(self.relu(self.bn(self.fc(features))))
        return features


class DecoderRNN(nn.Module):
    """LSTM decoder. Image feature initializes hidden state."""

    def __init__(self, vocab_size: int, embed_size: int = 256, hidden_size: int = 512, num_layers: int = 1, dropout: float = 0.3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.fc_h = nn.Linear(embed_size, hidden_size * num_layers)
        self.fc_c = nn.Linear(embed_size, hidden_size * num_layers)
        self.classifier = nn.Linear(hidden_size, vocab_size)
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.dropout = nn.Dropout(dropout)

    def init_hidden(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = features.size(0)
        h0 = torch.tanh(self.fc_h(features)).view(self.num_layers, batch_size, self.hidden_size).contiguous()
        c0 = torch.tanh(self.fc_c(features)).view(self.num_layers, batch_size, self.hidden_size).contiguous()
        return h0, c0

    def forward(self, features: torch.Tensor, captions: torch.Tensor) -> torch.Tensor:
        # captions: [B, L], input tokens are captions[:, :-1], target tokens are captions[:, 1:]
        inputs = captions[:, :-1]
        embeddings = self.dropout(self.embed(inputs))
        h0, c0 = self.init_hidden(features)
        outputs, _ = self.lstm(embeddings, (h0, c0))
        logits = self.classifier(outputs)
        return logits

    @torch.no_grad()
    def generate(self, features: torch.Tensor, bos_idx: int, eos_idx: int, max_len: int = 30) -> List[List[int]]:
        self.eval()
        batch_size = features.size(0)
        h, c = self.init_hidden(features)
        inputs = torch.full((batch_size, 1), bos_idx, dtype=torch.long, device=features.device)
        generated = []
        finished = torch.zeros(batch_size, dtype=torch.bool, device=features.device)
        for _ in range(max_len):
            emb = self.embed(inputs)
            output, (h, c) = self.lstm(emb, (h, c))
            logits = self.classifier(output.squeeze(1))
            next_ids = logits.argmax(dim=-1)
            generated.append(next_ids)
            finished |= next_ids.eq(eos_idx)
            inputs = next_ids.unsqueeze(1)
            if bool(finished.all()):
                break
        if not generated:
            return [[] for _ in range(batch_size)]
        generated = torch.stack(generated, dim=1).cpu().tolist()
        return generated


class EncoderAttention(nn.Module):
    """CNN encoder for attention model: image -> spatial visual features."""

    def __init__(self, attention_dim: int = 512, resnet_name: str = "resnet50", pretrained: bool = False, fine_tune: bool = False):
        super().__init__()
        resnet, out_dim = _get_resnet(resnet_name, pretrained)
        modules = list(resnet.children())[:-2]
        self.cnn = nn.Sequential(*modules)
        self.proj = nn.Linear(out_dim, attention_dim)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=0.3)
        self.set_fine_tune(fine_tune)

    def set_fine_tune(self, fine_tune: bool):
        for p in self.cnn.parameters():
            p.requires_grad = fine_tune

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        with torch.set_grad_enabled(any(p.requires_grad for p in self.cnn.parameters())):
            features = self.cnn(images)  # [B, C, H, W]
        features = features.permute(0, 2, 3, 1).contiguous()
        features = features.view(features.size(0), -1, features.size(-1))  # [B, num_pixels, C]
        features = self.dropout(self.relu(self.proj(features)))
        return features


class BahdanauAttention(nn.Module):
    def __init__(self, encoder_dim: int, hidden_size: int, attention_size: int):
        super().__init__()
        self.encoder_att = nn.Linear(encoder_dim, attention_size)
        self.decoder_att = nn.Linear(hidden_size, attention_size)
        self.full_att = nn.Linear(attention_size, 1)
        self.relu = nn.ReLU(inplace=True)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, encoder_out: torch.Tensor, decoder_hidden: torch.Tensor):
        # encoder_out: [B, num_pixels, encoder_dim], decoder_hidden: [B, hidden_size]
        att1 = self.encoder_att(encoder_out)
        att2 = self.decoder_att(decoder_hidden).unsqueeze(1)
        energy = self.full_att(self.relu(att1 + att2)).squeeze(2)
        alpha = self.softmax(energy)
        context = (encoder_out * alpha.unsqueeze(2)).sum(dim=1)
        return context, alpha


class DecoderAttention(nn.Module):
    """Attention based LSTM decoder."""

    def __init__(
        self,
        vocab_size: int,
        embed_size: int = 256,
        encoder_dim: int = 512,
        hidden_size: int = 512,
        attention_size: int = 512,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.attention = BahdanauAttention(encoder_dim, hidden_size, attention_size)
        self.decode_step = nn.LSTMCell(embed_size + encoder_dim, hidden_size)
        self.init_h = nn.Linear(encoder_dim, hidden_size)
        self.init_c = nn.Linear(encoder_dim, hidden_size)
        self.f_beta = nn.Linear(hidden_size, encoder_dim)
        self.sigmoid = nn.Sigmoid()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, vocab_size)

    def init_hidden(self, encoder_out: torch.Tensor):
        mean_encoder_out = encoder_out.mean(dim=1)
        h = torch.tanh(self.init_h(mean_encoder_out))
        c = torch.tanh(self.init_c(mean_encoder_out))
        return h, c

    def forward(self, encoder_out: torch.Tensor, captions: torch.Tensor) -> torch.Tensor:
        # captions: [B, L]. Predict captions[:, 1:] from captions[:, :-1]
        batch_size = encoder_out.size(0)
        inputs = captions[:, :-1]
        embeddings = self.dropout(self.embed(inputs))
        h, c = self.init_hidden(encoder_out)
        seq_len = inputs.size(1)
        logits = []

        for t in range(seq_len):
            context, _ = self.attention(encoder_out, h)
            gate = self.sigmoid(self.f_beta(h))
            context = gate * context
            lstm_input = torch.cat([embeddings[:, t, :], context], dim=1)
            h, c = self.decode_step(lstm_input, (h, c))
            logit = self.classifier(self.dropout(h))
            logits.append(logit)

        logits = torch.stack(logits, dim=1)
        return logits

    @torch.no_grad()
    def generate(self, encoder_out: torch.Tensor, bos_idx: int, eos_idx: int, max_len: int = 30) -> List[List[int]]:
        self.eval()
        batch_size = encoder_out.size(0)
        h, c = self.init_hidden(encoder_out)
        prev_word = torch.full((batch_size,), bos_idx, dtype=torch.long, device=encoder_out.device)
        generated = []
        finished = torch.zeros(batch_size, dtype=torch.bool, device=encoder_out.device)

        for _ in range(max_len):
            emb = self.embed(prev_word)
            context, _ = self.attention(encoder_out, h)
            gate = self.sigmoid(self.f_beta(h))
            context = gate * context
            lstm_input = torch.cat([emb, context], dim=1)
            h, c = self.decode_step(lstm_input, (h, c))
            logits = self.classifier(h)
            next_word = logits.argmax(dim=-1)
            generated.append(next_word)
            finished |= next_word.eq(eos_idx)
            prev_word = next_word
            if bool(finished.all()):
                break

        if not generated:
            return [[] for _ in range(batch_size)]
        generated = torch.stack(generated, dim=1).cpu().tolist()
        return generated
