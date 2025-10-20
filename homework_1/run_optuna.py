import optuna
import your_solution as y


def objective(trial: optuna.Trial) -> float:
    # Минимальный, понятный поиск
    cfg = {
        "per_device_train_batch_size": trial.suggest_categorical("per_device_train_batch_size", [4, 8]),
        "gradient_accumulation_steps": trial.suggest_categorical("gradient_accumulation_steps", [1, 2]),
        "learning_rate": trial.suggest_categorical("learning_rate", [5e-5, 1e-4, 2e-4]),
        "optim": trial.suggest_categorical("optim", ["adamw_torch", "adamw_torch_fused"]),
        "lr_scheduler_type": trial.suggest_categorical("lr_scheduler_type", ["cosine", "linear"]),
        "warmup_ratio": trial.suggest_categorical("warmup_ratio", [0.02, 0.05]),
        "weight_decay": trial.suggest_categorical("weight_decay", [0.01, 0.1]),
        # производительность/стабильность
        "torch_compile": True,
        "bf16": True,
        "gradient_checkpointing": True,
        # логирование/валидация/сейвы во время свипа — редкие/отключенные
        "logging_steps": 200,
        "eval_steps": 1100,
        "save_steps": 1100,
        "save_total_limit": 1,
        "load_best_model_at_end": False,
        "save_strategy": "no",  # экономим место
    }
    cfg["output_dir"] = f"{y.OUTPUT_DIR}/runs/optuna_t{trial.number}"
    res = y.train_model_with_overrides(cfg, generate_demo=False)
    return float(res.get("eval_loss", 1e9))


def main():
    study = optuna.create_study(direction="minimize", study_name="qwen_sweep")
    study.optimize(objective, n_trials=8)
    print("BEST_LOSS:", study.best_value)
    print("BEST_PARAMS:", study.best_params)

    # Перезапуск лучшей конфигурации для сохранения чекпоинта (один раз)
    best_cfg = dict(study.best_params)
    best_cfg.setdefault("bf16", True)
    best_cfg.setdefault("gradient_checkpointing", True)
    best_cfg.setdefault("torch_compile", True)
    best_cfg.update({
        "output_dir": f"{y.OUTPUT_DIR}/runs/optuna_best_final",
        "save_strategy": "steps",
        "save_steps": 1100,
        "save_total_limit": 1,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
    })
    print("Re-running best config to save final checkpoint...")
    y.train_model_with_overrides(best_cfg, generate_demo=True)


if __name__ == "__main__":
    main()
