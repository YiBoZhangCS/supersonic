import unittest

import torch

from supersonic.wm_eval import sample, window_indices


class ReplayTest(unittest.TestCase):
    def test_wrapped_and_done(self):
        # Chronological slots: 3,4,5,0,1,2. Only 5 -> 0 -> 1 is valid.
        ended = torch.tensor([[False, True, False, True, True, False]])
        _, idx = window_indices(ended, 3, 6, 2, 1213)
        self.assertEqual(idx.tolist(), [[5, 0, 1]])
        with self.assertRaises(ValueError):
            window_indices(ended, 3, 6, 3, 1213)

    def test_warmup_and_alignment(self):
        t = torch.arange(6).reshape(1, 6)
        data = dict(
            terminated=t == 0,
            truncated=t == 3,
            motion_time=t,
            state=t[..., None],
            action=t[..., None],
            prev_action=t[..., None] - 1,
            sim_ctx=torch.zeros(1, 6, 2),
        )
        ck = dict(replay=data, slot=4, filled=4)
        states, _, _, digest = sample(ck, 1213, 2)
        self.assertEqual(states.ravel().tolist(), [1, 2, 3])
        self.assertEqual(digest, sample(ck, 1213, 2)[-1])
        data["prev_action"][0, 2] = 100
        with self.assertRaisesRegex(ValueError, "offset"):
            sample(ck, 1213, 2)
