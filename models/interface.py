from abc import ABC

import lightning as L


class BaseMaskedLMModule(L.LightningModule, ABC):
    """Model interface for masked-token prediction."""

