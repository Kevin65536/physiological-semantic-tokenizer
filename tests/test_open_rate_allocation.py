from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "scripts"))
import score_open_rate_allocation as runner

packet = runner.packet


def fields(n):
    gen = np.random.default_rng(5)
    eeg = gen.integers(16, size=(n, 60))
    hb = gen.integers(np.tile([64, 4, 4, 4], 20), size=(n, 80))
    positions = packet.COMBINATIONS[-n:]
    return eeg, hb, positions


def test_exact_64_byte_formats_round_trip_and_account_for_metadata():
    eeg, hb, positions = fields(8)
    for mode in packet.MODES:
        indices = np.full((8, 4), 31 if mode in ("adaptive", "static_padded") else 127)
        encoded = packet.encode_packet(mode, 1, eeg, hb, positions, indices)
        assert len(encoded.tobytes()) == 8 * 64
        assert encoded.dtype == np.uint8
        restored, a, b, loc, ref = packet.inspect_packet(encoded, 1)
        assert restored == mode
        np.testing.assert_array_equal(a, eeg)
        np.testing.assert_array_equal(b, hb)
        np.testing.assert_array_equal(ref, indices)
        if mode == "adaptive":
            np.testing.assert_array_equal(loc, positions)
        else:
            assert loc is None


def test_reader_rejects_incorrect_profile_and_bad_route():
    eeg, hb, positions = fields(8)
    encoded = packet.encode_packet("adaptive", 1, eeg, hb, positions, np.full((8, 4), 31))
    with pytest.raises(ValueError, match="profile"):
        packet.inspect_packet(encoded, 0)
    data = packet.disassemble(encoded, packet.layout("adaptive"))
    data[0, 142] = 255
    invalid = packet.assemble([data], packet.layout("adaptive"))
    with pytest.raises(ValueError, match="allocation"):
        packet.inspect_packet(invalid, 1)


def test_signal_order_round_trips_with_global_site_identity():
    e, h = np.arange(2 * 60 * 8).reshape(2, 4, 15, 8), np.arange(40 * 60 * 2).reshape(40, 60, 2)
    np.testing.assert_array_equal(packet.unpack_eeg(packet.eeg_blocks(e)), e)
    np.testing.assert_array_equal(packet.unpack_hb(packet.hb_blocks(h)), h)
    np.testing.assert_array_equal(packet.select_top(np.ones((3, 10)), 4), np.tile([0, 1, 2, 3], (3, 1)))


def test_receiver_uses_only_payload_and_frozen_books_including_zero_detail(tmp_path):
    rng = np.random.default_rng(7)
    dims = lambda k, d: rng.normal(size=(k, d)).astype(np.float32)
    hb_book = runner.shape.codec.HBCodec("whole_residual", np.zeros(2, np.float32), np.ones(2, np.float32),
                                         dims(64, 120), dims(4, 40))
    detail = lambda n, d: np.vstack((np.zeros((1, d), np.float32), dims(n - 1, d)))
    books = packet.RateBooks(hb_book, np.zeros(8, np.float32), np.ones(8, np.float32), dims(16, 8),
                             {k: detail(1 << k, 96) for k in (5, 7)},
                             {k: detail(1 << k, 480) for k in (5, 7)}, detail(128, 576))
    e, h = dims(4, 480).reshape(4, 4, 15, 8), dims(80, 120).reshape(80, 60, 2)
    static = {mode: np.array([1, 2, 3, 4]) for mode in runner.STATIC}
    frozen, choices = runner.restore_state(runner.flatten_state(books, static))
    coarse = books.physical(*books.base(e, h)[2])
    for mode in runner.POLICY:
        bits = runner.exact_packet(books, mode, 0, e, h, static)
        replayed = runner.save_bytes(tmp_path / f"{mode}.bin", bits)
        response, _ = frozen.restore(replayed, 0, choices)
        if mode == "base_only":
            for x, old in zip(response, coarse, strict=True):
                np.testing.assert_array_equal(x, old)
        else:
            for x, old in zip(response, coarse, strict=True):
                assert x.shape == old.shape
            old_loss = np.square(coarse[0] - e).mean() + np.square(coarse[1] - h).mean()
            new_loss = np.square(response[0] - e).mean() + np.square(response[1] - h).mean()
            assert new_loss <= old_loss + 2e-6
