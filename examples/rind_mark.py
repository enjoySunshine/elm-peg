import traceback
from tinygrad import Tensor, dtypes, nn

def show(label, t):
    print(label, " ".join(f"{float(v):.7f}" for v in t.reshape(-1).numpy()))

def attempt(label, fn):
    try:
        show(label, fn())
    except Exception as exc:
        print(label, type(exc).__name__, exc)

logit = Tensor([0.0, 2.0, -1.0])
mark = Tensor([1.0, 1.0, 0.0])
multi = Tensor([[1.0, 0.5, -1.0], [0.0, 2.0, 0.5]])
cls = Tensor([0, 1], dtype=dtypes.int32)

show("原交叉", logit.binary_crossentropy_logits(mark))
attempt("焦点", lambda: logit.sigmoid_focal(mark, 0.25, 2.0))
attempt("多类", lambda: nn.SoftmaxFocal(0.25, 2.0)(multi, cls))

def graded(multi_side):
    if multi_side:
        x = Tensor([[1.0, 0.5, -1.0], [0.0, 2.0, 0.5]])
        y = Tensor([0, 1], dtype=dtypes.int32)
        nn.SoftmaxFocal(0.25, 2.0)(x, y).backward()
    else:
        x = Tensor([0.0, 2.0, -1.0])
        y = Tensor([1.0, 1.0, 0.0])
        x.sigmoid_focal(y, 0.25, 2.0).backward()
    return x.grad

try:
    show("焦记", graded(False))
except Exception as exc:
    traceback.print_exc()
    print("焦记", type(exc).__name__, exc)
try:
    show("多记", graded(True))
except Exception as exc:
    traceback.print_exc()
    print("多记", type(exc).__name__, exc)
