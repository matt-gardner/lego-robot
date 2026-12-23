"""A trace that shows only the background is repeated, not trained on."""
import numpy as np
import pytest

pytest.importorskip('mitsuba')
from so101.control_model.dense_wrist import LiveWristScene


def scene(images):
    made = object.__new__(LiveWristScene)
    made._started, made._pile, made.target_index, made.traced = None, 'a' * 64, 3, []
    made.start_wrist = lambda frame: (made.traced.append(frame), setattr(made, '_started', (frame, images.pop(0))))
    made.renderer = type('Renderer', (), dict(image=staticmethod(lambda pixels: pixels)))()
    return made


def test_blank_images_are_traced_again(capsys):
    blank, real = np.full((240, 320, 3), 148, np.uint8), np.full((240, 320, 3), 148, np.uint8)
    real[100:, :50] = 90
    made = scene([blank, real])
    made.start_wrist(7)
    assert made.render_wrist(7) is real and made.traced == [7, 7] and 'blank_wrist_image frame 7' in capsys.readouterr().out
    made = scene([real])
    assert made.render_wrist(1) is real and made.traced == [1]
    # An image from inside a piece is black, not blank: it is what the camera would see.
    black = np.zeros((240, 320, 3), np.uint8)
    assert scene([black]).render_wrist(1) is black
    with pytest.raises(RuntimeError, match='stays blank'):
        scene([blank] * 3).render_wrist(2)
