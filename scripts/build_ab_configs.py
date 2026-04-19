"""Build the two A/B configs — both identical EXCEPT data pipeline (cached vs real audio).

Init: dlvm_audioaug_p2_aug/best_model.pt (compliant teacher)
Same: 30 ep, lr=1e-5, BCE loss, no distill, no MNAR, no perch_distill, same eval split.
Differ: use_real_mosaic + use_audio_aug.
"""
import json

src = json.load(open("experiments_hdd/dlvm_audioaug_p2_aug/config.json"))
base = dict(src)
base.update({
    "epochs": 30,
    "phase": 2,
    "loss_fn": "bce",
    "lr": 1e-5,
    "batch_size": 96,
    "train_sources": ["train_audio", "ss_train"],
    "eval_split": "experiments/perch_eval/eval_split_v2.json",
    "mosaic_eval_dir": "experiments/perch_eval/mosaic_eval_v2",
    "use_self_distill": False,
    "init_from_teacher": True,
    "teacher_ckpt": "experiments_hdd/dlvm_audioaug_p2_aug/best_model.pt",
    "use_perch_distill": False,
    "use_mechanism": False,
    "num_workers": 12,
    "seed": 42,
})

cached = dict(base)
cached.update({
    "experiment_name": "ab_cached_finetune",
    "use_real_mosaic": False,
    "use_audio_aug": False,
})
json.dump(cached, open("configs/ab_cached_finetune.json", "w"), indent=2)

compliant = dict(base)
compliant.update({
    "experiment_name": "ab_compliant_finetune",
    "use_real_mosaic": True,
    "use_audio_aug": True,
    "n_perch_actors": 1,
    "trainer_gpu_index": -1,
    "perch_gpu_fraction": 1.0,
})
json.dump(compliant, open("configs/ab_compliant_finetune.json", "w"), indent=2)

print("wrote configs/ab_cached_finetune.json + configs/ab_compliant_finetune.json")
print(f"  cached:    use_real_mosaic={cached['use_real_mosaic']} use_audio_aug={cached['use_audio_aug']}")
print(f"  compliant: use_real_mosaic={compliant['use_real_mosaic']} use_audio_aug={compliant['use_audio_aug']}")
