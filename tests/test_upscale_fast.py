"""The fast upscale (upscale.fast) and the Upscale setting's modes (upscale.mode)."""
import numpy as np

from tex2ldraw import upscale


def test_old_settings_map_onto_the_modes():
    assert upscale.mode(True) == "learned"
    assert upscale.mode(False) == upscale.mode(None) == upscale.mode("nonsense") == ""
    assert upscale.mode("fast") == "fast" and upscale.mode("learned") == "learned"


def test_fast_makes_a_small_print_four_times_larger_with_flat_colours_and_sharp_lines():
    img = np.full((32, 32, 3), 255, np.uint8)
    img[8:24, 15] = (0, 0, 0)          # a line one pixel wide
    img[2:6, 2:6] = (250, 200, 0)      # a yellow dot
    up = upscale.fast(img)
    assert up.shape == (128, 128, 3)
    # the line keeps its strength: as dark as the source in its middle, not a grey smear
    assert up[64, 60:64].min() < 40
    # the white stays white away from the line and the dot keeps its colour
    assert (up[100:120, 100:120] > 245).all()
    assert np.abs(up[14, 14].astype(int) - (250, 200, 0)).max() < 25


def test_fast_does_less_than_four_times_on_a_big_print():
    up = upscale.fast(np.zeros((1024, 600, 3), np.uint8))
    assert up.shape == (2048, 1200, 3)


def test_the_views_get_the_print_upscaled_with_its_transparency_kept_on_disk(tmp_path, monkeypatch):
    import os
    from PIL import Image
    monkeypatch.setattr(upscale, "models_dir", lambda: str(tmp_path / "models"))
    img = np.zeros((16, 16, 4), np.uint8)
    img[4:12, 4:12] = (200, 30, 30, 255)  # a red square on a transparent print
    path = tmp_path / "print.png"
    Image.fromarray(img).save(path)
    out = upscale.image(str(path), "fast")
    big = np.asarray(Image.open(out))
    assert big.shape == (64, 64, 4)
    assert big[2, 2, 3] == 0 and big[32, 32, 3] == 255  # still transparent round it
    assert np.abs(big[32, 32, :3].astype(int) - (200, 30, 30)).max() < 25
    assert upscale.image(str(path), "fast") == out and os.path.getmtime(out)  # kept, not made again


def test_an_upscale_setting_carries_its_options_after_the_mode():
    assert upscale.spec("fast") == ("fast", upscale.FAST_SHARPEN, upscale.FAST_MEAN_SHIFT[1])
    assert upscale.spec("fast,3,40") == ("fast", 3.0, 40.0)
    assert upscale.spec("learned,3,10") == ("learned", 0.0, 10.0)  # Learned has no Sharpen
    assert upscale.spec("fast,99,-5") == ("fast", 4.0, 0.0)        # kept within their ranges
    assert upscale.mode("fast,1.5,28") == "fast"                   # the mode's own options: the mode alone
    assert upscale.mode("fast,3,40") == "fast,3,40" and upscale.mode("learned,0,10") == "learned,0,10"
    assert upscale.mode("nonsense,1,2") == ""


def test_sharpen_and_flatten_change_the_fast_upscale():
    rng = np.random.default_rng(1)
    img = np.clip(np.kron(rng.integers(0, 255, (8, 8, 3)), np.ones((8, 8, 1))) + rng.integers(-12, 12, (64, 64, 3)), 0, 255).astype(np.uint8)
    own = upscale.apply(img, "fast")
    assert np.array_equal(own, upscale.fast(img))
    soft, raw = upscale.apply(img, "fast,0,28"), upscale.apply(img, "fast,1.5,0")
    assert own.shape == soft.shape == raw.shape == (256, 256, 3)
    assert not np.array_equal(own, soft) and not np.array_equal(own, raw)
    # flattening leaves fewer different colours than the sharpened resize alone
    colours = lambda a: len(np.unique(a.reshape(-1, 3), axis=0))
    assert colours(own) < colours(raw)
