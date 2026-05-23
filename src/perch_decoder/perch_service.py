"""Ray actor that serves validated Perch 2.0 features (TF, `perch` conda env) to the
torch trainer (`audio dataset` env). Decouples Perch (TF) from the decoder (torch) so the
real pipeline — audio mosaic -> mixed waveform -> Perch -> (spatial, logits) — runs as a
parallel, GPU-scheduled service instead of a feature-space approximation.
"""
import numpy as np
import ray


@ray.remote(num_gpus=1)
class PerchExtractor:
    """Extracts Perch 2.0 spatial_embedding + protohead logits for a batch of 5s
    waveforms. Constructed inside the `perch` conda env (TF + perch-hoplite)."""

    def __init__(self):
        import os
        import tensorflow as tf
        mem_mb = int(os.environ.get("PERCH_MEM_MB", "0"))   # >0: hard cap so actors share a GPU with the trainer
        for g in tf.config.list_physical_devices("GPU"):
            try:
                if mem_mb > 0:
                    tf.config.set_logical_device_configuration(
                        g, [tf.config.LogicalDeviceConfiguration(memory_limit=mem_mb)])
                else:
                    tf.config.experimental.set_memory_growth(g, True)
            except Exception:
                pass
        from perch_hoplite.zoo import model_configs
        self._tf = tf
        self.model = model_configs.load_model_by_name("perch_v2")
        self.sig = self.model.model.signatures["serving_default"]
        self.target_peak = self.model.target_peak

    def extract(self, wavs):
        """wavs: (B, 160000) float32 -> (spatial (B,16,4,1536) f16, logits (B,14795) f16)."""
        framed = self.model.normalize_audio(np.ascontiguousarray(wavs, np.float32), self.target_peak)
        out = self.sig(inputs=self._tf.constant(framed, self._tf.float32))
        return (np.asarray(out["spatial_embedding"]).astype(np.float16),
                np.asarray(out["label"]).astype(np.float16))

    def ping(self):
        import sys
        return sys.executable


def make_perch_pool(n_actors, runtime_env=None, num_gpus=1.0):
    """Create n_actors PerchExtractor actors in the perch env. `num_gpus` is the GPU fraction PER actor
    (e.g. 0.5 packs 2 actors/GPU). Perch is overhead/sync-bound (~185 win/s, ~20% GPU per actor), so
    packing several actors per GPU multiplies throughput by filling the idle GPU time."""
    rt = runtime_env if runtime_env is not None else {"conda": "perch"}
    return [PerchExtractor.options(runtime_env=rt, num_gpus=num_gpus).remote() for _ in range(n_actors)]
