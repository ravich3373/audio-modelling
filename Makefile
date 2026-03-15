# audio dataset+ 2026 — Makefile
# Activate your conda env before running: conda activate audio
# Usage: make <target> [ARGS="--flag value"]

PYTHON := PYTHONUNBUFFERED=1 python

# Defaults (override on CLI: make train EPOCHS=10 GPUS=0,1)
EXPERIMENT ?= baseline
MODEL_NAME ?= tf_efficientnetv2_s
EPOCHS     ?= 30
BATCH_SIZE ?= 64
LR         ?= 1e-3
GPUS       ?= 0
FOLD       ?= 0
WANDB      ?=

WANDB_FLAG := $(if $(WANDB),,--no_wandb)

# ============================================================
# Data preparation
# ============================================================

.PHONY: prepare
prepare: ## Create fold splits and verify label mappings
	$(PYTHON) scripts/prepare_data.py

# ============================================================
# Training
# ============================================================

.PHONY: train
train: ## Train a model. Override: make train EXPERIMENT=exp1 EPOCHS=50 GPUS=0,1
	$(PYTHON) scripts/train.py \
		--experiment_name $(EXPERIMENT) \
		--model_name $(MODEL_NAME) \
		--epochs $(EPOCHS) \
		--batch_size $(BATCH_SIZE) \
		--lr $(LR) \
		--gpus $(GPUS) \
		--val_fold $(FOLD) \
		$(WANDB_FLAG) $(ARGS)

.PHONY: perch-decoder
perch-decoder: ## Train the Perch-decoder on cached Perch features (single GPU). Override: make perch-decoder EXPERIMENT=pd_r1 ARGS="--epochs 30 --rank_weight 0.5 --gpu 0"
	$(PYTHON) scripts/perch_decoder_train.py \
		--config configs/perch_decoder.json \
		--experiment_name $(EXPERIMENT) \
		$(WANDB_FLAG) $(ARGS)

.PHONY: train-all-folds
train-all-folds: ## Train all 5 folds sequentially
	@for fold in 0 1 2 3 4; do \
		echo "=== Training fold $$fold ==="; \
		$(MAKE) train FOLD=$$fold EXPERIMENT=$(EXPERIMENT)_fold$$fold; \
	done

.PHONY: train-all-folds-parallel
train-all-folds-parallel: ## Train all 5 folds in parallel (1 GPU each, uses GPUs 0-3 + waits)
	@for fold in 0 1 2 3; do \
		gpu=$$fold; \
		echo "=== Launching fold $$fold on GPU $$gpu ==="; \
		$(PYTHON) scripts/train.py \
			--experiment_name $(EXPERIMENT)_fold$$fold \
			--model_name $(MODEL_NAME) \
			--epochs $(EPOCHS) \
			--batch_size $(BATCH_SIZE) \
			--lr $(LR) \
			--gpus $$gpu \
			--val_fold $$fold \
			$(WANDB_FLAG) $(ARGS) & \
	done; \
	wait; \
	echo "=== Launching fold 4 on GPU 0 ==="; \
	$(PYTHON) scripts/train.py \
		--experiment_name $(EXPERIMENT)_fold4 \
		--model_name $(MODEL_NAME) \
		--epochs $(EPOCHS) \
		--batch_size $(BATCH_SIZE) \
		--lr $(LR) \
		--gpus 0 \
		--val_fold 4 \
		$(WANDB_FLAG) $(ARGS)

# V3 training: SED + Focal + EMA + Mosaic + class weights
V3_CONFIG     ?= configs/v3_ema_mosaic.json
N_FOLDS_TRAIN ?= 3
INIT_FROM     ?=

# If INIT_FROM is set (e.g. v2_sed_focal), each fold inits from that experiment's best_model.pt
INIT_FLAG = $(if $(INIT_FROM),--init_weights experiments/$(INIT_FROM)_fold$$fold/best_model.pt,)

.PHONY: train-v3
train-v3: ## Train v3 from config. Override: make train-v3 INIT_FROM=v2_sed_focal WANDB=1
	@name=$$(python3 -c "import json; print(json.load(open('$(V3_CONFIG)'))['experiment_name'])"); \
	for fold in $$(seq 0 $$(($(N_FOLDS_TRAIN)-1))); do \
		echo "=== Training $${name}_fold$$fold (fold $$((fold+1))/$(N_FOLDS_TRAIN)) ==="; \
		$(PYTHON) scripts/train.py \
			--config $(V3_CONFIG) \
			--experiment_name $${name}_fold$$fold \
			--gpus 0 \
			--val_fold $$fold \
			$(INIT_FLAG) \
			$(WANDB_FLAG) $(ARGS); \
	done; \
	echo "=== All $(N_FOLDS_TRAIN) folds complete ==="

# ============================================================
# Ablation experiments
# ============================================================

.PHONY: ablation-list
ablation-list: ## List all ablation configs and their dependencies
	$(PYTHON) scripts/run_ablations.py --mode list

.PHONY: ablation-smoke
ablation-smoke: ## Smoke test all ablation configs (1 epoch each, 4 GPUs)
	$(PYTHON) scripts/run_ablations.py --mode smoke --gpus 4

.PHONY: ablation-run
ablation-run: ## Run full ablations. Override: make ablation-run GROUP=loss
	$(PYTHON) scripts/run_ablations.py --mode full --gpus 4 $(if $(GROUP),--group $(GROUP),)

.PHONY: ablation-analyze
ablation-analyze: ## Analyze ablation results and generate report
	$(PYTHON) scripts/analyze_ablations.py --metric val_ap --output research_reports/ablation_results.md
	$(PYTHON) scripts/analyze_ablations.py --metric ss_auc --output research_reports/ablation_results_ss.md

ANALYZE_EXP ?= ablation_baseline

.PHONY: analyze
analyze: ## Analyze a single experiment. Override: make analyze ANALYZE_EXP=my_exp
	$(PYTHON) scripts/analyze_run.py --experiment $(ANALYZE_EXP)

.PHONY: compare
compare: ## Compare two experiments. Usage: make compare EXP_A=baseline EXP_B=variant
	$(PYTHON) scripts/compare_runs.py --exp_a $(EXP_A) --exp_b $(EXP_B)

# ============================================================
# DINO Pre-training
# ============================================================

DINO_CONFIG ?= configs/dino_pretrain.json

.PHONY: pretrain-dino
pretrain-dino: ## DINO self-distillation pre-training
	$(PYTHON) scripts/pretrain_dino.py \
		--config $(DINO_CONFIG) \
		$(WANDB_FLAG) $(ARGS)

# ============================================================
# Evaluation
# ============================================================

.PHONY: eval
eval: ## Evaluate on train soundscapes. Override: make eval EXPERIMENT=exp1
	$(PYTHON) scripts/eval_soundscape.py \
		--experiment $(EXPERIMENT) $(ARGS)

.PHONY: eval-last
eval-last: ## Evaluate using last_model.pt instead of best
	$(PYTHON) scripts/eval_soundscape.py \
		--experiment $(EXPERIMENT) --model last_model.pt $(ARGS)

ENSEMBLE_PREFIX ?= v2_sed_focal
POWER ?= 1.0

.PHONY: eval-ensemble
eval-ensemble: ## Evaluate ensemble on train soundscapes with TTA
	$(PYTHON) scripts/ensemble_inference.py \
		--experiment_prefix $(ENSEMBLE_PREFIX) \
		--power $(POWER) $(ARGS)

.PHONY: eval-ensemble-no-tta
eval-ensemble-no-tta: ## Evaluate ensemble without TTA
	$(PYTHON) scripts/ensemble_inference.py \
		--experiment_prefix $(ENSEMBLE_PREFIX) \
		--no_tta --power $(POWER) $(ARGS)

# ============================================================
# Pseudolabeling
# ============================================================

PL_THRESHOLD ?= 0.5
PL_ROUND ?= 1

.PHONY: pseudolabel
pseudolabel: ## Generate pseudolabels from ensemble
	$(PYTHON) scripts/pseudolabel.py \
		--experiment_prefix $(ENSEMBLE_PREFIX) \
		--threshold $(PL_THRESHOLD) \
		--round $(PL_ROUND) $(ARGS)

# ============================================================
# Submission
# ============================================================

.PHONY: submission
submission: ## Generate submission CSV (local test_soundscapes)
	$(PYTHON) scripts/make_submission.py \
		--experiment $(EXPERIMENT) $(ARGS)

# ============================================================
# Monitoring
# ============================================================

.PHONY: gpu
gpu: ## Show GPU utilization
	nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader

.PHONY: gpu-watch
gpu-watch: ## Watch GPU utilization (refreshes every 2s)
	watch -n 2 nvidia-smi

.PHONY: experiments
experiments: ## List all experiments with their best metrics
	@echo "Experiment | Best Val AP | Best Val AUC"
	@echo "-----------|------------|-------------"
	@for dir in experiments/*/; do \
		name=$$(basename $$dir); \
		if [ -f "$$dir/history.json" ]; then \
			best=$$(python3 -c "import json; h=json.load(open('$$dir/history.json')); best=max(h, key=lambda x: x['val_ap']); print(f'{best[\"val_ap\"]:.4f} | {best[\"val_auc\"]:.4f}')"); \
			echo "$$name | $$best"; \
		else \
			echo "$$name | (running or failed)"; \
		fi \
	done

# ============================================================
# Utilities
# ============================================================

.PHONY: clean
clean: ## Remove __pycache__ and .pyc files
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; true
	find . -name "*.pyc" -delete 2>/dev/null; true

.PHONY: disk
disk: ## Show disk usage
	@echo "Project:"
	@du -sh .
	@echo "Experiments:"
	@du -sh experiments/*/ 2>/dev/null || echo "  (none)"
	@echo "Data:"
	@du -sh data/
	@echo "Free:"
	@df -h . | tail -1 | awk '{print $$4}'

.PHONY: help
help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-25s\033[0m %s\n", $$1, $$2}'

.DEFAULT_GOAL := help
