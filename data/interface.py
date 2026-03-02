from abc import ABC

import lightning as L


class BaseMLMDataModule(L.LightningDataModule, ABC):
    """Data module interface for masked-token prediction tasks."""

