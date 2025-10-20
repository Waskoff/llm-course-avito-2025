### Быстрый старт
- Сборка образа:
```bash
docker build -t llm-hw1:latest .
```
- Запуск обучения с параметрами из кода (W&B через прокси):
```bash
docker run --rm --gpus '"device=1"' --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -e WANDB_API_KEY=... -e WANDB_MODE=online \
  -e AVITO_HTTP_PROXY="http://prx-squid-rev.msk.avito.ru:9090" \
  -e AVITO_HTTPS_PROXY="http://prx-squid-rev.msk.avito.ru:9090" \
  -e HF_HOME=/app/.cache/huggingface \
  -v $(pwd):/app -w /app llm-hw1:latest \
  python3 -u -c "from your_solution import train_model; train_model()"
```
- Остановка по времени: встроен колбэк `TimeoutCallback` на 30 минут.


### Обучение (30 минут)
- Основная функция: `train_model()` в `your_solution.py` — запускает тренинг с параметрами из `TRAINING_CONFIG`.
- Рекомендуемые значения (подбирались свипом):
  - `per_device_train_batch_size=8`, `gradient_accumulation_steps=2`
  - `learning_rate=2e-4`, `lr_scheduler_type='linear'`, `warmup_ratio=0.05`
  - `optim='adamw_torch'`, `weight_decay=0.1`
  - `bf16=True`, `gradient_checkpointing=True`, `torch_compile=True`
  - `eval_strategy='steps'`, `eval_steps=1100`, `logging_steps=200`
  - `save_strategy='steps'`, `save_steps=1100`, `save_total_limit=1`
  - `load_best_model_at_end=True`, `metric_for_best_model='eval_loss'`, `greater_is_better=False`
- В конце всегда выполняется финальный `evaluate()` и принудительное сохранение `checkpoint-final` в `output_dir/runs/.../`.

Пример онлайнового прогона:
- W&B Project: [`your_project_name`](https://wandb.ai/ebshashkov-avito/your_project_name)
- Последний ран: [`x35ls7gy`](https://wandb.ai/ebshashkov-avito/your_project_name/runs/x35ls7gy)

### Результаты (пример)
- `eval_loss`: `5.7671` (по логу из примера онлайнового запуска, 30 минут тренинга).
- Тренд `train/loss` и `eval/loss` виден в W&B и в `trainer_state.json` (поле `log_history`).


### Подбор гиперпараметров (Optuna)
- Скрипт: `run_optuna.py`. Хранит результаты в `sqlite:///output_dir/optuna.db` (персистентно).
- Во время свипа чекпоинты не сохраняются (`save_strategy='no'`) — экономия места. Затем лучший конфиг перезапускается единоразово для сохранения чекпоинта.
```bash
docker run --rm --gpus '"device=1"' --ipc=host \
  -e WANDB_MODE=disabled -e HF_HOME=/app/.cache/huggingface \
  -v $(pwd):/app -w /app llm-hw1:latest \
  python3 -u run_optuna.py
```

### Соответствие заданию
- Модель: Qwen3 ~1B — совпадает, архитектура не менялась.
- Датасет и сплит: `wikimedia/wikipedia` (RU), первые 5000 в валидацию — соблюдено.
- 30 минут и логирование: есть колбэк-таймер, метрики в W&B и `trainer_state.json`.
- Результаты: снижался `loss`, финальный `eval_loss` зафиксирован.

по поводу генераций,

они не совсем осмысленные модель требует дальнешего обучения, пример вывода модели:

промпт:
"Придумай короткую сказку про кота-программиста." 

ответ: 
"В 2008 году в результате боя программ во время, а с мая июня 2009 года — первый в Санкт-Петербурге. После того, в том числе в качестве сочинений происходили бои котов. На месте день также директором не только и был освобождён. В том же году он с «Бой» и «Ванку-Анджелес» (В. И. А. А. К. С.), в которой с. — «Спна-Ф» (ныне — «Вязф»).

Летом 2010 года был призван на роль в «Ванкуте» за команду «Бейон», «Музла», «Витебский день», «Научная». С 2014 года перешёл в «Призск-Хракс»"



