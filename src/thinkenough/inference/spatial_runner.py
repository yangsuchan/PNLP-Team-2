"""Frozen Qwen runner with a reusable visual prefix for object-list permutations."""
from contextlib import contextmanager
from dataclasses import replace

from thinkenough.config import load_inference_config
from thinkenough.inference.qwen3_vl_runner import Qwen3VLRunner


@contextmanager
def decoding(runner, limit, *, greedy=False):
    previous = runner.config.generation
    values = {"max_new_tokens": limit}
    if greedy:
        values.update(do_sample=False, presence_penalty=0.0)
    runner.config.generation = replace(previous, **values)
    try:
        yield
    finally:
        runner.config.generation = previous


class SpatialRunner(Qwen3VLRunner):
    """Rewind to the same visual prefix between permutations, including recurrent state."""
    saved_visual = None
    share_visual = True

    def clear_visual(self):
        self.saved_visual = None

    def _prepare_inputs(self, sample, **kw):
        self.media_key = (sample.video_path, sample.image_path, tuple(sample.extra_image_paths), sample.system)
        return super()._prepare_inputs(sample, **kw)

    def _prefill_text_tail(self, inputs, chunk_size=512):
        types = inputs.get("mm_token_type_ids")
        if not self.share_visual or types is None or "past_key_values" in inputs:
            return super()._prefill_text_tail(inputs, chunk_size)
        media = types[0].nonzero()
        if not media.numel():
            return super()._prefill_text_tail(inputs, chunk_size)
        ids = inputs["input_ids"]
        end = max(chunk_size, int(media[-1].item()) + 1)
        if end >= ids.shape[1] - 1:
            return super()._prefill_text_tail(inputs, chunk_size)
        prefix = ids[:, :end]
        saved = self.saved_visual
        if saved is not None and saved[0] == self.media_key and self._torch.equal(saved[1], prefix):
            _, _, cache, states, delta = saved
            cache.crop(end)
            for layer, conv, recurrent in states:
                layer.conv_states.copy_(conv)
                layer.recurrent_states.copy_(recurrent)
            self.model.model.rope_deltas = delta
        else:
            self.clear_visual()
            del saved
            initial = dict(inputs)
            for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
                initial[key] = initial[key][:, :end]
            self.model.model.rope_deltas = None
            cache = self.model.model(**initial, use_cache=True).past_key_values
            states = [(layer, layer.conv_states.clone(), layer.recurrent_states.clone())
                      for layer in cache.layers if getattr(layer, "is_conv_states_initialized", False)]
            delta = self.model.model.rope_deltas
            self.saved_visual = (self.media_key, prefix.clone(), cache, states,
                                 None if delta is None else delta.clone())
        for start in range(end, ids.shape[1]-1, chunk_size):
            tail = ids[:, start:min(start+chunk_size, ids.shape[1]-1)]
            self.model.model(input_ids=tail, past_key_values=cache, use_cache=True)
        return {"input_ids": ids, "attention_mask": inputs["attention_mask"], "past_key_values": cache}


def load_runner(root):
    runner = SpatialRunner(load_inference_config(root / "configs/pilot.yaml", repo_root=root))
    runner.chunk_text_prefill = True
    runner.load()
    return runner
