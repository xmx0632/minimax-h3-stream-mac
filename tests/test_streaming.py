import gc

from h3stream.streaming import NoopBackend, run_layer_sequence


class Layer:
    alive = 0
    peak = 0

    def __init__(self, amount):
        self.amount = amount
        Layer.alive += 1
        Layer.peak = max(Layer.peak, Layer.alive)

    def __del__(self):
        Layer.alive -= 1


def test_only_one_layer_is_live():
    Layer.alive = Layer.peak = 0
    hidden, timings = run_layer_sequence(
        0,
        ["0", "1", "2"],
        loader=lambda name: Layer(int(name) + 1),
        forward=lambda layer, value, _name: value + layer.amount,
        backend=NoopBackend(),
    )
    gc.collect()
    assert hidden == 6
    assert len(timings) == 3
    assert Layer.peak == 1
    assert Layer.alive == 0

