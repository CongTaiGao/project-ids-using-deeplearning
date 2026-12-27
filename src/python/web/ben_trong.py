"""Đọc giá trị trung gian khi MSLG-CAE suy luận.

Dùng forward hook chỉ để sao chép đầu ra của từng lớp. Trọng số, luồng tính và công thức điểm giữ
nguyên: điểm lấy từ scoring.ce_scores như demo.cham, các bước thành phần được tính lại để trình bày
rồi đối chiếu với điểm đó.
"""

from dataclasses import dataclass
from threading import Lock

import numpy as np
import torch

_LOCK = Lock()


@dataclass(frozen=True)
class Vet:
    """Kết quả của một lượt suy luận. Mảng có dạng kênh × vị trí."""

    text: str
    ids: np.ndarray            # 216
    length: int                # số ký tự hợp lệ, không tính đệm
    embedding: np.ndarray      # 32 × 216
    branches: tuple            # ba nhánh 256 × 108
    latent: np.ndarray         # 69 × 54, trước cổng
    gate: np.ndarray           # 69
    gated: np.ndarray          # 69 × 54, sau cổng
    logits: np.ndarray         # V × 216
    output: np.ndarray         # mã ký tự có xác suất cao nhất tại mỗi vị trí hợp lệ
    errors: np.ndarray         # lỗi tái tạo từng ký tự ở nhiệt độ chấm điểm
    top: np.ndarray            # vị trí các lỗi lớn nhất, giảm dần
    power_mean: float
    length_factor: float
    score: float


@torch.no_grad()
def theo_doi(model, vocab, limit, text):
    from python import data, losses, scoring

    ids = torch.tensor([data.encode_char_level(text, vocab, limit)])
    seen = {}

    def keep(name):
        def hook(_module, _inputs, output):
            seen[name] = output
        return hook

    layers = {"embedding": model.embedding, "latent": model.encoder, "gate": model.gate_module,
              **{f"branch{i}": layer for i, layer in enumerate(model.branches)}}
    # Mô hình dùng chung cho mọi phiên nên mỗi lần chỉ một lượt được gắn hook.
    with _LOCK:
        handles = [layer.register_forward_hook(keep(name)) for name, layer in layers.items()]
        try:
            logits = model(ids)
        finally:
            for handle in handles:
                handle.remove()

    score = float(scoring.ce_scores(model, logits, ids)[0])
    length = max(int(ids.ne(model.pad_index).sum()), 1)
    errors = losses.char_ce_tokens(logits / model.score_temperature, ids)[0][:length]
    k = max(int((torch.tensor(length) * model.score_top_fraction).ceil()), 1)
    top = errors.sort(descending=True, stable=True).indices[:k]
    power = model.score_error_power
    mean = float(errors[top].pow(power).mean().pow(1 / power))
    factor = (length / limit) ** model.score_length_power
    if not np.isclose(mean * factor, score, rtol=1e-5, atol=1e-9):
        raise ValueError(f"Các bước chấm điểm cho {mean * factor}, khác điểm của mô hình {score}")
    gated, gate = seen["gate"]
    return Vet(
        text=text, ids=ids[0].numpy(), length=length,
        embedding=seen["embedding"][0].T.numpy(),
        branches=tuple(seen[f"branch{i}"][0].numpy() for i in range(len(model.branches))),
        latent=seen["latent"][0].numpy(), gate=gate[0].numpy(), gated=gated[0].numpy(),
        logits=logits[0].numpy(), output=logits[0].argmax(0)[:length].numpy(),
        errors=errors.numpy(), top=top.numpy(), power_mean=mean, length_factor=factor, score=score,
    )
