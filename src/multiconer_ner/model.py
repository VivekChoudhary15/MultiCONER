"""
Model layer for the MultiCoNER multilingual NER pipeline.

Thin wrapper around a HuggingFace transformer backbone (XLM-RoBERTa,
mDeBERTa, ...) with a token-classification head and an optional linear-chain
CRF. Handles saving / loading of the model, tokenizer, config, and label
mappings.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig, PreTrainedTokenizerBase


# --------------------------------------------------------------------------- #
# Stage A4: Gated Fusion (inspired by DAMO-NLP U-RaNER infusion + PAI entity-aware attention)
#
# Architecture:
#   z = g * k_context + (1 - g) * h_sentence
#   where g = sigmoid(MLP([h_sentence; context_pooled]))
#
# The gate lets the model learn to trust or ignore retrieved context per token.
# When knowledge is wrong/irrelevant, g -> 0 and the model falls back to
# backbone sentence representations (which have already attended to context).
# --------------------------------------------------------------------------- #
class _GatedFusion(nn.Module):
    """Gated fusion layer: z_t = g_t * k_t + (1 - g_t) * h_t.

    Inspired by DAMO-NLP U-RaNER infusion (post-infusion performed best) and
    PAI's entity-aware attention mechanism. Each sentence token attends over
    the retrieved-context tokens to get its own knowledge vector k_t, and a
    per-token gate g_t decides how much of it to use.

    A single mean-pooled context vector shared by all tokens made the gate
    collapse to 0 (A4 v1), so k_t is token-specific, and the gate starts
    mostly closed (g ~ 0.05) so it can open where the context helps.
    """

    def __init__(self, hidden_size: int, gate_hidden: int = 256, num_heads: int = 8,
                 init_gate_bias: float = -3.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.gate_proj = nn.Linear(hidden_size * 2, gate_hidden)
        self.gate_act = nn.ReLU()
        self.gate_out = nn.Linear(gate_hidden, 1)
        nn.init.constant_(self.gate_out.bias, init_gate_bias)
        self.sigmoid = nn.Sigmoid()

    def forward(
        self,
        sequence_output: torch.Tensor,
        context_mask: torch.BoolTensor,
    ) -> torch.Tensor:
        """Args: sequence_output (B, T, H) backbone states (context + sentence);
        context_mask (B, T) True at context subword positions.
        Returns (B, T, H) with fusion applied at sentence positions."""
        has_context = context_mask.any(dim=1)  # (B,)
        # Rows without context attend everywhere (avoids an all-masked softmax,
        # which gives NaN); their output is discarded below.
        key_padding_mask = ~context_mask & has_context.unsqueeze(1)
        knowledge, _ = self.attn(
            sequence_output, sequence_output, sequence_output,
            key_padding_mask=key_padding_mask, need_weights=False,
        )  # (B, T, H): k_t for every token

        gate_input = torch.cat([sequence_output, knowledge], dim=-1)  # (B, T, 2H)
        gate = self.sigmoid(self.gate_out(self.gate_act(self.gate_proj(gate_input))))  # (B, T, 1)

        fused = gate * knowledge + (1 - gate) * sequence_output
        # Sentences without retrieved context keep h unchanged.
        fused = torch.where(has_context.view(-1, 1, 1), fused, sequence_output)
        # Zero out context positions (only sentence positions matter for NER).
        return fused * (~context_mask).unsqueeze(-1).to(fused.dtype)


# --------------------------------------------------------------------------- #
# Stage A3: Coarse-to-fine label mapping (67 fine -> 13 coarse tags)
# --------------------------------------------------------------------------- #

# The six official MultiCoNER II coarse groups.
COARSE_GROUPS: Dict[str, List[str]] = {
    "LOC": ["Facility", "HumanSettlement", "Station", "OtherLOC"],
    "CW": ["ArtWork", "MusicalWork", "Software", "VisualWork", "WrittenWork"],
    "GRP": ["AerospaceManufacturer", "CarManufacturer", "MusicalGRP", "ORG",
            "PrivateCorp", "PublicCorp", "SportsGRP"],
    "PER": ["Artist", "Athlete", "Cleric", "Politician", "Scientist",
            "SportsManager", "OtherPER"],
    "PROD": ["Clothing", "Drink", "Food", "Vehicle", "OtherPROD"],
    "MED": ["AnatomicalStructure", "Disease", "MedicalProcedure",
            "Medication/Vaccine", "Symptom"],
}

COARSE_LABELS: List[str] = ["O"] + [
    f"{p}-{g}" for g in COARSE_GROUPS for p in ("B", "I")
]
COARSE_LABEL2ID = {label: i for i, label in enumerate(COARSE_LABELS)}
COARSE_ID2LABEL = {i: label for i, label in enumerate(COARSE_LABELS)}

FINE_TO_COARSE: Dict[str, str] = {"O": "O"}
for _group, _fine_types in COARSE_GROUPS.items():
    for _fine in _fine_types:
        for _p in ("B", "I"):
            FINE_TO_COARSE[f"{_p}-{_fine}"] = f"{_p}-{_group}"


def fine_to_coarse_labels(fine_labels: List[int], fine_id2label: Dict[int, str],
                          coarse_label2id: Dict[str, int]) -> List[int]:
    """Map fine-grained label IDs to coarse label IDs."""
    return [
        coarse_label2id[FINE_TO_COARSE.get(fine_id2label.get(l, "O"), "O")]
        for l in fine_labels
    ]


# ---------------------------------------------------------------------------
# Compatibility wrapper around the installed CRF package.
#
# PyPI distributes the CRF implementation under the mixed-case name "TorchCRF"
# (forward(h, labels, mask) + viterbi_decode(h, mask)), while the canonical
# "torchcrf" API uses (emissions, tags, mask) forward + decode(emissions, mask).
# This wrapper normalises both to a single interface used by MultilingualNER.
# ---------------------------------------------------------------------------
class _CRF(nn.Module):
    """Unified CRF interface: forward(emissions, tags, mask) -> loss;
    decode(emissions, mask) -> List[List[int]]."""

    def __init__(self, num_labels: int):
        super().__init__()
        backend = None
        try:
            from torchcrf import CRF as _CRFBackend  # type: ignore
            backend = _CRFBackend(num_labels, batch_first=True)
            self._kind = "torchcrf"
        except Exception:
            try:
                from TorchCRF import CRF as _CRFBackend  # type: ignore
                backend = _CRFBackend(num_labels)  # no batch_first arg
                self._kind = "TorchCRF"
            except Exception as exc:
                raise ImportError(
                    "Neither torchcrf nor TorchCRF is installable/importable: "
                    f"{exc}"
                ) from exc
        self.backend = backend

    def forward(
        self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.BoolTensor
    ) -> torch.Tensor:
        """Return mean negative log-likelihood (scalar)."""
        if self._kind == "torchcrf":
            # torchcrf.forward returns the LOG-LIKELIHOOD (higher = better), so
            # negate it to get a loss to minimise.
            return -self.backend(emissions, tags, mask=mask, reduction="mean")
        # TorchCRF also returns log-likelihood; negate its batch mean for NLL.
        nll = self.backend(emissions, tags, mask)
        if nll.dim() > 0:
            nll = nll.mean()
        return -nll

    def decode(
        self, emissions: torch.Tensor, mask: torch.BoolTensor
    ) -> list:
        """Return best tag-index sequences (List[List[int]])."""
        if self._kind == "torchcrf":
            return self.backend.decode(emissions, mask)
        # TorchCRF: viterbi_decode(h, mask).
        return self.backend.viterbi_decode(emissions, mask)


class MultilingualNER(nn.Module):
    """
    Multilingual NER model.

    Architecture:
        transformer_backbone -> dropout -> linear_classifier (num_labels)
    Optionally appends a linear-chain CRF over the tag sequence.
    """

    def __init__(
        self,
        model_name: str,
        num_labels: int,
        id2label: Dict[int, str],
        label2id: Dict[str, int],
        classifier_dropout: float = 0.1,
        use_crf: bool = False,
        freeze_backbone: bool = False,
        coarse_head: bool = False,
        use_gated_fusion: bool = False,
        gated_fusion_hidden: int = 256,
    ):
        super().__init__()
        self.model_name = model_name
        self.num_labels = num_labels
        self.id2label = id2label
        self.label2id = label2id
        self.use_crf = use_crf
        self.use_gated_fusion = use_gated_fusion
        self.gated_fusion_hidden = gated_fusion_hidden

        hf_config = AutoConfig.from_pretrained(
            model_name,
            num_labels=num_labels,
            id2label={str(k): v for k, v in id2label.items()},
            label2id=label2id,
            classifier_dropout=classifier_dropout,
        )
        self.backbone = AutoModel.from_pretrained(model_name, config=hf_config)
        self.dropout = nn.Dropout(hf_config.classifier_dropout or classifier_dropout)
        self.classifier = nn.Linear(hf_config.hidden_size, num_labels)

        self.crf = None
        if use_crf:
            try:
                self.crf = _CRF(num_labels)
            except ImportError as exc:
                print(
                    f"[model] WARNING: {exc}; falling back to linear head. "
                    "Install it with: pip install pytorch-crf"
                )
                self.use_crf = False

        # --- Stage A3: Auxiliary coarse head ---
        self.coarse_head = None
        if coarse_head:
            self.coarse_head = nn.Linear(hf_config.hidden_size, len(COARSE_LABELS))

        # --- Stage A4: Gated fusion layer ---
        self.gated_fusion = None
        if use_gated_fusion:
            self.gated_fusion = _GatedFusion(hf_config.hidden_size, gated_fusion_hidden)

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

    @staticmethod
    def _compact(
        logits: torch.Tensor, word_mask: torch.Tensor, labels: Optional[torch.Tensor] = None
    ):
        """Gather the first-subword position of every word to the left.

        Labels are only defined on the first subword of each word (others are
        -100), so the CRF / predictions must run over those positions only.
        Otherwise predictions contain one tag per *subword* (incl. <s>, </s>)
        and no longer line up with the gold word-level tags.

        Returns (emissions [B, W, L], mask [B, W] bool, tags [B, W] or None).
        """
        word_mask = word_mask.bool()
        B, _, L = logits.shape
        lengths = word_mask.sum(dim=1)                      # (B,)
        W = max(int(lengths.max().item()), 1)
        # Stable sort puts True positions first, preserving their order.
        order = torch.argsort((~word_mask).to(torch.int8), dim=1, stable=True)[:, :W]
        emissions = logits.gather(1, order.unsqueeze(-1).expand(B, W, L))
        mask = torch.arange(W, device=logits.device).unsqueeze(0) < lengths.unsqueeze(1)
        tags = None
        if labels is not None:
            tags = labels.gather(1, order).clamp(min=0)
            tags = tags.masked_fill(~mask, 0)
        # torchcrf requires the first timestep of every sequence to be on.
        mask[:, 0] = True
        return emissions, mask, tags

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        coarse_labels: Optional[torch.Tensor] = None,
        no_context_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        sequence_output = self.dropout(outputs.last_hidden_state)

        # --- Stage A4: Gated fusion ---
        # Fuse retrieved context with sentence representations via a learned gate.
        # When context is irrelevant, gate -> 0 and model falls back to h_sentence.
        if self.use_gated_fusion and self.gated_fusion is not None and context_mask is not None:
            sequence_output = self.gated_fusion(sequence_output, context_mask)

        logits = self.classifier(sequence_output)  # (B, T, num_labels)

        # --- Stage A3: Coarse head ---
        coarse_logits = None
        if self.coarse_head is not None:
            coarse_logits = self.coarse_head(sequence_output)  # (B, T, num_coarse)

        loss = None
        loss_terms = {}
        if labels is not None:
            # --- Fine-grained loss ---
            if self.use_crf and self.crf is not None:
                emissions, mask, tags = self._compact(logits.float(), labels != -100, labels)
                # CRF negative log-likelihood over word-level positions (mean NLL).
                loss_fine = self.crf(emissions, tags, mask)
            else:
                flat_logits = logits.float().view(-1, self.num_labels)
                flat_labels = labels.view(-1)
                if (flat_labels != -100).any():
                    loss_fine = nn.functional.cross_entropy(
                        flat_logits, flat_labels, ignore_index=-100
                    )
                else:
                    loss_fine = torch.tensor(0.0, device=logits.device)

            # --- Coarse head loss ---
            loss_coarse = torch.tensor(0.0, device=logits.device)
            if self.coarse_head is not None and coarse_labels is not None:
                flat_coarse_logits = coarse_logits.float().view(-1, len(COARSE_LABELS))
                flat_coarse_labels = coarse_labels.view(-1)
                valid = flat_coarse_labels != -100
                if valid.any():
                    loss_coarse = nn.functional.cross_entropy(
                        flat_coarse_logits[valid], flat_coarse_labels[valid]
                    )

            # --- No-context loss (if context was used, mask it out) ---
            loss_no_context = torch.tensor(0.0, device=logits.device)
            if no_context_mask is not None:
                # no_context_mask: True for positions that are NOT context (i.e., real words)
                # We compute CE only on those positions to force the model to
                # not over-rely on retrieved context.
                flat_logits_nc = logits.float().view(-1, self.num_labels)
                flat_labels_nc = labels.view(-1)
                flat_mask = no_context_mask.view(-1).bool()
                valid = (flat_labels_nc != -100) & flat_mask
                if valid.any():
                    loss_no_context = nn.functional.cross_entropy(
                        flat_logits_nc[valid], flat_labels_nc[valid]
                    )

            # Auxiliary terms are returned separately; the trainer weights them.
            loss = loss_fine
            loss_terms = {
                "loss_fine": loss_fine,
                "loss_coarse": loss_coarse,
                "loss_no_context": loss_no_context,
            }

        return {"loss": loss, "logits": logits, "coarse_logits": coarse_logits, **loss_terms}

    def decode(self, logits: torch.Tensor, word_mask: torch.Tensor) -> list:
        """Decode logits into word-level tag strings (one list per sentence).

        ``word_mask`` marks the first subword of every word (``labels != -100``).
        Output length per sentence == number of words kept after truncation,
        so it lines up exactly with the gold tags.
        """
        emissions, mask, _ = self._compact(logits.float(), word_mask)
        n_words = word_mask.bool().sum(dim=1).tolist()
        predictions: list = []
        if self.use_crf and self.crf is not None:
            # Viterbi decoding -> valid BIO path.
            best_paths = self.crf.decode(emissions, mask)
        else:
            best_paths = emissions.argmax(dim=-1).tolist()
        for path, n in zip(best_paths, n_words):
            predictions.append([self.id2label[p] for p in path[:n]])
        return predictions

    def predict_tags(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        word_mask: torch.Tensor,
    ) -> list:
        """Return predicted word-level tag strings (list of lists)."""
        self.eval()
        with torch.no_grad():
            outputs = self.forward(input_ids=input_ids, attention_mask=attention_mask)
        return self.decode(outputs["logits"], word_mask)

    def save(self, output_dir: str | Path, tokenizer: PreTrainedTokenizerBase) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Backbone weights + config.
        self.backbone.save_pretrained(output_dir)
        # Classifier + dropout weights.
        torch.save(self.classifier.state_dict(), output_dir / "classifier.bin")
        torch.save(self.dropout.state_dict(), output_dir / "dropout.bin")
        # CRF weights (if present).
        if self.use_crf and self.crf is not None:
            torch.save(self.crf.state_dict(), output_dir / "crf.bin")
        # Gated fusion weights (if present).
        if self.use_gated_fusion and self.gated_fusion is not None:
            torch.save(self.gated_fusion.state_dict(), output_dir / "gated_fusion.bin")
        if self.coarse_head is not None:
            torch.save(self.coarse_head.state_dict(), output_dir / "coarse_head.bin")

        # Tokenizer.
        tokenizer.save_pretrained(output_dir)

        # Label maps + config.
        with open(output_dir / "label2id.json", "w", encoding="utf-8") as f:
            json.dump(self.label2id, f, indent=2, ensure_ascii=False)
        with open(output_dir / "id2label.json", "w", encoding="utf-8") as f:
            json.dump({str(k): v for k, v in self.id2label.items()}, f, indent=2, ensure_ascii=False)

        model_cfg = {
            "model_name": self.model_name,
            "num_labels": self.num_labels,
            "use_crf": self.use_crf,
            "coarse_head": self.coarse_head is not None,
            "use_gated_fusion": self.use_gated_fusion,
            "gated_fusion_hidden": self.gated_fusion_hidden,
        }
        with open(output_dir / "model_config.json", "w", encoding="utf-8") as f:
            json.dump(model_cfg, f, indent=2)

    def load_weights(self, ckpt_dir: str | Path) -> None:
        """Load backbone/classifier/CRF weights from a checkpoint dir IN PLACE
        (keeps the same parameter objects, so an existing optimizer stays valid)."""
        ckpt_dir = Path(ckpt_dir)
        saved_backbone = AutoModel.from_pretrained(ckpt_dir)
        self.backbone.load_state_dict(saved_backbone.state_dict())
        del saved_backbone
        self.classifier.load_state_dict(
            torch.load(ckpt_dir / "classifier.bin", map_location="cpu")
        )
        if self.coarse_head is not None:
            self.coarse_head.load_state_dict(
                torch.load(ckpt_dir / "coarse_head.bin", map_location="cpu")
            )
        crf_path = ckpt_dir / "crf.bin"
        if self.use_crf and self.crf is not None:
            if not crf_path.exists():
                raise FileNotFoundError(f"{crf_path} missing (checkpoint trained without CRF?)")
            self.crf.load_state_dict(torch.load(crf_path, map_location="cpu"))
        # Gated fusion weights.
        gf_path = ckpt_dir / "gated_fusion.bin"
        if self.use_gated_fusion and self.gated_fusion is not None:
            if not gf_path.exists():
                raise FileNotFoundError(f"{gf_path} missing (checkpoint trained without gated fusion?)")
            self.gated_fusion.load_state_dict(torch.load(gf_path, map_location="cpu"))

    @classmethod
    def load(cls, output_dir: str | Path) -> "MultilingualNER":
        output_dir = Path(output_dir)
        with open(output_dir / "label2id.json", "r", encoding="utf-8") as f:
            label2id = json.load(f)
        with open(output_dir / "id2label.json", "r", encoding="utf-8") as f:
            id2label = {int(k): v for k, v in json.load(f).items()}
        if {v: k for k, v in label2id.items()} != id2label:
            raise ValueError(f"Inconsistent checkpoint label mappings: {output_dir}")
        with open(output_dir / "model_config.json", "r", encoding="utf-8") as f:
            model_cfg = json.load(f)

        # Build the backbone straight from the saved weights in output_dir.
        model = cls(
            model_name=str(output_dir),
            num_labels=model_cfg["num_labels"],
            id2label=id2label,
            label2id=label2id,
            use_crf=model_cfg.get("use_crf", False),
            coarse_head=model_cfg.get("coarse_head", False),
            use_gated_fusion=model_cfg.get("use_gated_fusion", False),
            gated_fusion_hidden=model_cfg.get("gated_fusion_hidden", 256),
        )
        model.model_name = model_cfg["model_name"]
        if model_cfg.get("use_crf") and not model.use_crf:
            raise ImportError("The checkpoint requires a CRF backend; refusing to use a random linear decoder")

        classifier_path = output_dir / "classifier.bin"
        model.classifier.load_state_dict(
            torch.load(classifier_path, map_location="cpu")
        )
        if model.coarse_head is not None:
            model.coarse_head.load_state_dict(
                torch.load(output_dir / "coarse_head.bin", map_location="cpu")
            )
        dropout_path = output_dir / "dropout.bin"
        if dropout_path.exists():
            model.dropout.load_state_dict(
                torch.load(dropout_path, map_location="cpu")
            )
        crf_path = output_dir / "crf.bin"
        if model.use_crf:
            model.crf.load_state_dict(torch.load(crf_path, map_location="cpu"))
        if model.gated_fusion is not None:
            model.gated_fusion.load_state_dict(
                torch.load(output_dir / "gated_fusion.bin", map_location="cpu")
            )

        return model
