from enum import Enum

class ModelProvider(str, Enum):
    GOOGLE = "GOOGLE"
    # Offline hashing embeddings: for tests / no-internet demos only
    LOCAL = "LOCAL"
