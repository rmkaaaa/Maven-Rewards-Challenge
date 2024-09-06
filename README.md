# Maven Rewards · café offers

[Data / Данные](https://mavenanalytics.io/data-playground/cafe-rewards-offers)

Which offers are viewed before completion? / Какие предложения просматривают до выполнения условий?

All results are local. Nothing was submitted to a competition.

Все результаты получены локально. Заявки на соревнования не отправлялись.

[Notebook / Ноутбук](study.ipynb) · [Results / Результаты](trials.json)

## Holdout / Проверка · ROC AUC 0.841112

SQLite summaries and four RFM segments describe the month. The funnel uses 63,078 fully observed deliveries. Events in the same hour cannot establish order. Discount offers had fewer views than BOGO (70.65% vs 83.80%), yet more completions strictly after a view (38.07% vs 31.12% of deliveries). Test discounts against a randomized control before increasing spend. Overlapping offers prevent causal attribution.

The additional completion model excludes informational offers. It uses purchases strictly before delivery and trains only on expired windows. Selection uses hour 336, testing uses 2,480 deliveries at hour 576. Only short promotions have complete follow-up that late. The eight-leaf booster performed best on validation.

Сводки SQL и четыре группы RFM описывают месяц. В воронке 63 078 рассылок с полным сроком наблюдения. События одного часа не упорядочены. Скидки открывали реже, чем предложения «два по цене одного» (70,65% против 83,80%), но чаще выполняли условия после просмотра (38,07% против 31,12% рассылок). Акции пересекаются, поэтому до увеличения бюджета стоит проверить скидки на случайной контрольной группе.

Модель выполнения условий исключает информационные сообщения. Использованы покупки до рассылки и только завершённые обучающие окна. Выбор модели на 336-м часу, проверка на 2 480 отправках на 576-м часу. К концу наблюдения успели завершиться лишь короткие акции. На валидации победил бустинг с восемью листьями.

| Validation / Валидация | ROC AUC |
| --- | ---: |
| terms | 0.599580 |
| history | 0.792525 |
| spend | 0.800508 |
| frequency | 0.633517 |
| both | 0.815202 |
| penalty | 0.816591 |
| boost4 | 0.830579 |
| boost8 | 0.831801 |
| boost16 | 0.830837 |
| boost32 | 0.828248 |

## Reproduce / Повторить

Put the source files in `data/` and run from the repository root with Python 3.12. Outputs stay in `output/`.

Поместите исходные файлы в `data/` и выполните команды из корня проекта с Python 3.12. Результаты сохраняются в `output/`.

```bash
python -m pip install -r requirements.txt
python check_inputs.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python train.py
python check_output.py
python -m unittest
diff trials.json output/trials.json
```

Git author and committer dates were reconstructed retrospectively to reflect a 2024 study schedule.
