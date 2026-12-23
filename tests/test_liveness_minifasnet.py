import numpy as np
import pytest

from bioauth.core.errors import ConfigError
from bioauth.face.liveness_minifasnet import MiniFASNetLiveness
from tests.fakes import make_box


class StubNet:
    """Records the blob it is given and answers with fixed logits (class 1 = real)."""

    def __init__(self, logits=(0.0, 0.0), shape=None):
        self.logits = np.array(logits, dtype=np.float32)
        self.shape = shape
        self.blobs = []

    def setInput(self, blob):  # noqa: N802
        self.blobs.append(blob)

    def forward(self):
        if self.shape is not None:
            return np.zeros(self.shape, dtype=np.float32)
        return self.logits[None]


def real_logits(p):
    """Logits whose softmax gives P(real) = p."""
    return (0.0, float(np.log(p / (1 - p))))


@pytest.fixture
def models(tmp_path):
    a, b = tmp_path / "a.onnx", tmp_path / "b.onnx"
    a.write_bytes(b"x")
    b.write_bytes(b"x")
    return str(a), str(b)


def make(models, v1=(0.0, 0.0), v2=(0.0, 0.0)):
    live = MiniFASNetLiveness(*models)
    live._nets = [StubNet(v1), StubNet(v2)]
    return live


def frame(h=100, w=120):
    return np.random.default_rng(0).integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_missing_model_files(models, tmp_path):
    with pytest.raises(ConfigError):
        MiniFASNetLiveness(str(tmp_path / "nope.onnx"), models[1])
    with pytest.raises(ConfigError):
        MiniFASNetLiveness(models[0], str(tmp_path / "nope.onnx"))


def test_nets_are_lazy(models):
    assert MiniFASNetLiveness(*models)._nets is None


def test_empty_samples(models):
    with pytest.raises(ValueError):
        make(models).score([])


def test_input_is_bgr_0_255_nchw_80x80(models):
    live = make(models)
    f = np.zeros((100, 120, 3), dtype=np.uint8)
    f[..., 0], f[..., 1], f[..., 2] = 10, 200, 250  # distinct B, G, R
    live.score([(f, make_box(40, 30, 30, 30))])
    for net in live._nets:
        (blob,) = net.blobs
        assert blob.shape == (1, 3, 80, 80) and blob.dtype == np.float32
        assert [float(blob[0, c].mean()) for c in range(3)] == [10.0, 200.0, 250.0]


def test_softmax_index_1_is_real_and_min_of_two(models):
    live = make(models, v1=real_logits(0.9), v2=real_logits(0.6))
    assert live.score([(frame(), make_box(40, 30, 30, 30))]) == pytest.approx(0.6, abs=1e-6)
    live = make(models, v1=real_logits(0.2), v2=real_logits(0.7))
    assert live.score([(frame(), make_box(40, 30, 30, 30))]) == pytest.approx(0.2, abs=1e-6)


def test_mean_over_frames(models):
    live = make(models)
    live._nets = [StubNet(real_logits(0.8)), StubNet(real_logits(0.8))]

    def forward_for(net):
        def fwd():
            return np.array([real_logits(next(seq_for[id(net)]))], dtype=np.float32)

        return fwd

    seq_for = {id(n): iter([0.8, 0.4]) for n in live._nets}
    for n in live._nets:
        n.forward = forward_for(n)
    s = live.score([(frame(), make_box(40, 30, 30, 30))] * 2)
    assert s == pytest.approx(0.6, abs=1e-6)


def crop_window(live, box, shape=(100, 120)):
    """The part of the frame fed to the V1SE net, found via a frame whose pixels encode x and y."""
    h, w = shape
    f = np.zeros((h, w, 3), dtype=np.uint8)
    f[..., 0] = np.arange(w)[None, :] % 256  # B = x
    f[..., 1] = np.arange(h)[:, None] % 256  # G = y
    live.score([(f, box)])
    blob = live._nets[0].blobs[-1][0]
    return blob[0].min(), blob[0].max(), blob[1].min(), blob[1].max()


@pytest.mark.parametrize(
    "box",
    [
        make_box(0, 0, 20, 20),
        make_box(100, 80, 20, 20),
        make_box(100, 0, 20, 20),
        make_box(0, 80, 20, 20),
        make_box(50, 40, 20, 20),
        make_box(-5, -5, 30, 30),
        make_box(0, 0, 400, 400),  # oversized face
    ],
)
def test_crop_stays_inside_frame(models, box):
    x0, x1, y0, y1 = crop_window(make(models), box)
    assert 0 <= x0 <= x1 <= 119 and 0 <= y0 <= y1 <= 99


def test_crop_scale_and_shift(models):
    # 20x20 face in the corner: 4.0x window is 80 px, shifted to start at 0 (not centred on the face)
    x0, x1, y0, y1 = crop_window(make(models), make_box(0, 0, 20, 20))
    assert (x0, y0) == (0, 0) and 78 <= x1 <= 80 and 78 <= y1 <= 80
    # near the far corner: window is shifted back so it ends at the frame edge
    x0, x1, y0, y1 = crop_window(make(models), make_box(100, 80, 20, 20))
    assert x1 >= 118 and y1 >= 98 and 38 <= x0 <= 41 and 18 <= y0 <= 21


def test_v2_uses_smaller_crop(models):
    live = make(models)
    f = frame(200, 200)
    box = make_box(90, 90, 20, 20)
    live.score([(f, box)])
    # same pixels, different window sizes -> the blobs differ
    assert not np.array_equal(live._nets[0].blobs[0], live._nets[1].blobs[0])


@pytest.mark.parametrize("box", [make_box(10, 10, 0, 20), make_box(10, 10, 20, 0), make_box(10, 10, -5, 20)])
def test_degenerate_box(models, box):
    with pytest.raises(ValueError):
        make(models).score([(frame(), box)])


@pytest.mark.parametrize("shape", [(1, 1), (1, 3, 1), (2, 2), (2,)])
def test_unexpected_output_shape(models, shape):
    live = make(models)
    live._nets[0].shape = shape
    with pytest.raises(ValueError):
        live.score([(frame(), make_box(40, 30, 30, 30))])


@pytest.mark.parametrize("which", [0, 1])
def test_nan_from_either_net_is_an_error(models, which):
    # min(0.99, nan) is 0.99 in Python: a broken second net must not be ignored.
    logits = [real_logits(0.99), real_logits(0.99)]
    logits[which] = (float("nan"), 0.0)
    live = make(models, *logits)
    with pytest.raises(ValueError, match="finite"):
        live.score([(frame(), make_box())])


def test_each_net_has_its_own_crop_scale(models):
    """V1SE sees 4.0x the face, V2 2.7x: a 20 px face in the corner gives ~80 px and ~54 px windows."""
    live = make(models)
    f = np.zeros((200, 200, 3), dtype=np.uint8)
    f[..., 0] = np.arange(200)[None, :]  # B = x
    live.score([(f, make_box(0, 0, 20, 20))])
    spans = [float(net.blobs[0][0, 0].max() - net.blobs[0][0, 0].min()) for net in live._nets]
    assert 77 <= spans[0] <= 81 and 52 <= spans[1] <= 56
