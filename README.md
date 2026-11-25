# wsreg - проверка идеи "регуляризатор над весами" (этапы 0-3)

Скрипты работают на CPU; `task_cls.py` и `task_seg.py` также используют CUDA,
если она доступна. Для GTX 1050 Ti подготовлен Docker-образ с PyTorch 2.2.2
cu118; запуск из контейнера требует доступной NVIDIA GPU.

## Обучение в Docker на GTX 1050 Ti

Образ рассчитан на Linux x86_64 и Python 3.10. GTX 1050 Ti относится к Pascal
(compute capability 6.1); CUDA 11.8 и PyTorch 2.2.2 выбраны как консервативный
стек для этой карты. CUDA-библиотеки идут с PyTorch wheel, поэтому CUDA Toolkit
на хосте не нужен. Нужны установленный NVIDIA-драйвер и NVIDIA Container Toolkit,
настроенный для Docker. Для CUDA 11.8 рекомендуется драйвер Linux не старее
520.61.05; более новый совместимый драйвер подходит.

Соберите образ на Linux-хосте:

    docker build --platform linux/amd64 -t wsreg-gpu:cu118 .

Проверьте, что Docker видит видеокарту:

    docker run --rm --gpus all wsreg-gpu:cu118 -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"

Контейнер требует CUDA (`REQUIRE_CUDA=1`) и завершится с ошибкой, а не будет
незаметно обучать на CPU. Вне Docker скрипты сохраняют CPU fallback.

При запуске обучения контейнер сам скачает отсутствующие IDX-файлы нужного
датасета по HTTPS, проверит gzip-архивы и сохранит их в `/data/mnist` или
`/data/fmnist`. Подключите `/data` как записываемый volume, чтобы загрузки
сохранились между запусками; уже скачанные файлы повторно не загружаются.
Пример запуска сегментации G-U-Net с конфигурацией `g32_30_20` (замените её
на `u32` для обычного U-Net):

    mkdir -p data runs
    docker run --rm --gpus all --user "$(id -u):$(id -g)" \
      -v "$PWD/data:/data" \
      -v "$PWD/runs:/workspace/runs" \
      wsreg-gpu:cu118 task_seg.py g32_30_20 30 runs/seg_g32_30_20.json

Пример классификации Fashion-MNIST:

    docker run --rm --gpus all --user "$(id -u):$(id -g)" \
      -v "$PWD/data:/data" \
      -v "$PWD/runs:/workspace/runs" \
      wsreg-gpu:cu118 task_cls.py fmnist res16 20 runs/fmnist_res16.json

Логи, JSON с конфигом и веса `.pt` появятся в смонтированной папке `runs`.
Файлы весов сохраняются на CPU и могут загружаться независимо от устройства,
на котором запускалось обучение. Для локального запуска без Docker установите
`torch` и `pillow` подходящим для вашей платформы способом; GPU-скрипты выберут
CUDA автоматически, если сборка PyTorch её поддерживает.

В `task_cls.py` планировщик задаётся через `LR_SCHEDULER`: `cosine` (по
умолчанию), `constant` или `linear`. Линейный режим убывает от начального LR
к нулю за число эпох запуска; выбранный режим и LR каждой эпохи записываются
в JSON.

## Проверки

В окружении с установленным PyTorch установите тестовые зависимости и запустите
быстрые проверки контрактов моделей:

    python -m pip install -r requirements-test.txt
    python -m pytest -q tests

## CPU / M1

Для запуска старых этапов на M1:

    pip install torch pillow

Данные: Omniglot с GitHub (два zip-архива, 16 МБ):

    mkdir -p data/omni && cd data/omni
    curl -L -O https://raw.githubusercontent.com/brendenlake/omniglot/master/python/images_background.zip
    curl -L -O https://raw.githubusercontent.com/brendenlake/omniglot/master/python/images_evaluation.zip
    unzip -q images_background.zip && unzip -q images_evaluation.zip && cd ../..
    python3 prep_data.py data/omni data/omniglot28.pt

Порядок запуска (времена - на 2 ядрах CPU; на M1 ожидается в 1.5-3 раза быстрее):

    mkdir -p runs
    python3 zoo.py data/omniglot28.pt bg 300 32 200 runs/zoo_train.pt 0      # 17 мин, зоопарк: 300 задач x 32 старта
    python3 zoo.py data/omniglot28.pt bg 40 16 200 runs/zoo_val.pt 300       # 1 мин, 40 валидационных задач
    python3 zoo.py data/omniglot28.pt ev 100 8 200 runs/zoo_new.pt 0         # 2 мин, 100 задач из evaluation-набора
    python3 pretrain.py data/omniglot28.pt runs/backbone.pt                   # 2 мин, бэкбон для базовой линии B3
    python3 train_f.py runs/zoo_train.pt inv 0 runs/f_inv_untrained.pt       # F без обучения (контроль)
    python3 train_f.py runs/zoo_train.pt inv 3000 runs/f_inv.pt              # 35 мин, инвариантная F, 4000 параметров
    python3 eval_f.py runs/f_inv.pt runs/zoo_val.pt                           # retrieval на новых задачах
    python3 eval_f.py runs/f_inv.pt runs/zoo_new.pt
    python3 fewshot.py data/omniglot28.pt runs/zoo_train.pt runs/f_inv.pt val 20 2 "b0,l2:300,r1:100,r2proj:100,r2kde:10" runs/fs_val.json
    python3 fewshot.py data/omniglot28.pt runs/zoo_train.pt runs/f_inv.pt test 40 2 "b0,l2:300,l2:1000,zooinit,b3full,b3head,r1:100,r2proj:100,r2kde:10" runs/fs_test.json
    python3 diag.py data/omniglot28.pt                                        # куда регуляризатор уводит эмбеддинг

Аргументы zoo.py: данные, split (bg = background-набор, ev = evaluation-набор), число задач, число стартов, число шагов, выходной файл, смещение в списке задач.
Аргументы fewshot.py: данные, зоопарк, файл F, режим (val или test), число символов, эпизодов на символ, список методов через запятую (метод:lambda), выходной json.

Методы в fewshot.py:

- b0 - случайный старт, без регуляризации
- l2:L - штраф L * mean(w^2)
- zooinit - старт со случайной сети зоопарка; zoomean - со среднего зоопарка
- b3full - старт с предобученного на 300 задачах бэкбона, учим всё; b3head - бэкбон заморожен, учим только выход
- r1:L - согласованность: K=4 копий, штраф L * разброс F(f_k)
- r2proj:L - штраф L * квадрат расстояния F(f) до главного подпространства эмбеддингов зоопарка (90% дисперсии)
- r2kde:L - штраф L * (-log плотности) по ядерной оценке на эмбеддингах зоопарка

Файлы:

- common.py - совместимый фасад для подготовки данных и обучения пачек классификаторов
- fnet.py, fdet.py - совместимые re-export регуляризаторов из wsreg/regularizers/
- wsreg/tasks/omniglot/ - Omniglot: генерация данных, обучение F, classifier/few-shot и диагностика; корневые CLI-файлы сохраняют прежние команды
- visualization/ - построение графиков и анализ результатов, включая jacdir.py и thr_rules.py
- wsreg/data/omniglot_prep.py и omniglot_prep_s.py - подготовка Omniglot; корневые prep_data*.py оставлены shim
- wsreg/data/mnist_canvas.py - чтение IDX и генерация воспроизводимых canvas-данных для сегментации
- wsreg/data/image_classification.py - загрузка тензорных наборов и аугментация сдвигами
- wsreg/data/augmentations.py - аугментации handwriting-изображений; augment.py оставлен shim
- wsreg/tasks/ - CLI классификации, сегментации и GB-экспериментов; корневые скрипты сохраняют старые команды
- wsreg/models/classification.py - фабрика Net для CNN, ResNet и вариантов с генерируемыми весами
- wsreg/models/weight_mlp.py - схема, прямой проход и инициализация плоского вектора весов
- wsreg/models/gb.py - кодирования и декодирование G-сетей; gbcommon.py оставлен совместимым фасадом
- wsreg/models/generated.py, resnet.py, layers.py - генераторы весов и блоки архитектур
- wsreg/models/unet.py - U-Net и G-U-Net; независимая от CLI модель для тестов и повторного использования
- wsreg/regularizers/ - инвариантные weight-space представления и детерминированные проекции
- wsreg/tasks/classifier_training.py - обучение пачек weight-vector классификаторов и AUROC
- visualization/ - графики и сводные таблицы; старые root-команды оставлены как обёртки
- pretrain2_net.py - совместимый re-export моделей для старых скриптов
