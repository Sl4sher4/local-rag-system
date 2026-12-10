from typing import Optional
import torch
from FlagEmbedding import BGEM3FlagModel
from app.core.config import settings


class HybridEmbedder:
    def __init__(self):
        self._model: Optional[BGEM3FlagModel] = None
        self.has_cuda: bool = torch.cuda.is_available()

    @property
    def model(self) -> BGEM3FlagModel:
        """Modeli ilk kullanımda veya sunucu açılışında (lifespan) belleğe yükler."""
        if self._model is None:
            self.has_cuda = torch.cuda.is_available()
            device_label = (
                f"CUDA GPU ({torch.cuda.get_device_name(0)})"
                if self.has_cuda
                else "CPU (Uyarı: PyTorch CPU sürümü kurulu, GPU kullanılmıyor!)"
            )
            print(f"[Embedder] {settings.EMBEDDING_MODEL} yükleniyor -> Cihaz: {device_label}", flush=True)

            kwargs = {"use_fp16": settings.USE_FP16 and self.has_cuda}
            if settings.EMBEDDER_DEVICE:
                kwargs["devices"] = settings.EMBEDDER_DEVICE
            self._model = BGEM3FlagModel(settings.EMBEDDING_MODEL, **kwargs)
        return self._model

    def load(self) -> None:
        _ = self.model

    def encode(self, texts: list[str]) -> tuple[list, list]:
        """
        Metin listesi için hem dense hem sparse vektörleri üretir.
        chunk_size=1200 karakter (~350-450 token) olduğundan max_length=1024
        veri kaybı olmadan 8192 varsayılanına göre 3-5 kat daha hızlı ve düşük bellekli çalışır.
        """
        if not texts:
            return [], []

        mdl = self.model
        batch_size = 32 if self.has_cuda else 8

        output = mdl.encode(
            texts,
            batch_size=batch_size,
            max_length=1024,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False
        )
        dense_vecs = output["dense_vecs"].tolist()

        sparse_vecs = []
        for lexical_weights in output["lexical_weights"]:
            indices = [int(k) for k in lexical_weights.keys()]
            values = [float(v) for v in lexical_weights.values()]
            sparse_vecs.append({"indices": indices, "values": values})

        if self.has_cuda and len(texts) > 32:
            torch.cuda.empty_cache()

        return dense_vecs, sparse_vecs


embedder = HybridEmbedder()
