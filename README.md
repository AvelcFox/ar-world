# AR World Core (Rust)

Универсальное кроссплатформенное пространственное ядро для AR-миров на чистом Rust с экспортом через C ABI (`world_core.h`).

Архитектура рассчитана на iOS, Android/XR и любые движки; доступные режимы локализации зависят от того, какие raw camera/depth/IMU потоки отдаёт устройство (**Unity, Unreal, Godot, Swift, Kotlin**).

## Возможности
- **Разреженная 3D TSDF-карта**: интеграция сырых метрических depth-кадров в мировых координатах без использования platform plane anchors или готового world mesh.
- **Многослойная карта высот (`Multi-layer Heightmap`)**: до 3 уровней поверхности в одной клетке `(x, z)` (пол, бордюр, ступенька, стол/балкон, «пол ниже пола»).
- **Разделение статики и динамики**: после присвоения семантического класса `Person / Car / Bike` такие объекты не пишутся в статическую карту.
- **Кластеризация и трекинг динамики**: `DynamicTracker` оценивает ID и скорость уже обнаруженных динамических кластеров. Семантическая модель и её runtime пока не подключены.
- **2D `ESDF`**: мгновенный расчёт расстояния до ближайшей стены или препятствия. Это пока навигационный слой поверх 3D TSDF, а не полноценная 3D collision query.
- **Анти-провалы (`resolve_step`)**: безопасная проверка шага для любого персонажа (упор в пол, блокировка стен, неизвестных зон, динамики и определение спрыгивания).
- **Буфер окклюзии**: компактная карта глубины + маска динамики для перекрытия виртуальных объектов реальными людьми.
- **Проверенный след (`Breadcrumbs`)**: история реального пути пользователя.
- **Реплей сессий и экспорт навигационного слоя в `.obj`**: отладка базовой карты проходит на ПК без постоянной пересборки мобильного приложения. Экспорт TSDF mesh ещё предстоит добавить.

## Текущее состояние и ограничения
- Рабочий путь depth → sparse TSDF + навигационная карта реализован в Rust и доступен через C ABI.
- iOS-клиент передаёт Gray8 luma и `sceneDepth` как отдельные sensor streams; ARKit plane detection, anchors и scene mesh не запрашиваются и не используются.
- Добавлен собственный depth point-to-plane ICP odometry с IMU prediction. ARKit camera pose в iOS-клиенте теперь только записывается как reference для сравнения и не передаётся в ядро.
- Полноценный RGB-only VIO, IMU bias estimation, loop closure и relocalization ещё не реализованы; depth ICP — первый рабочий локализатор, а не законченная SLAM-система.
- Gray8 поток уже доходит до Rust perception boundary, но текущий локализатор пока не использует его для RGB-only VIO. Устройства без depth-потока пока не получают полноценную геометрическую реконструкцию; для них нужен RGB feature VIO / stereo. Это относится и к обычному iPhone 12 без LiDAR.
- `world_create_default` больше не генерирует фальшивую тестовую комнату. Mock backend оставлен только для тестов и симулятора.

## Структура
```text
ar-world/
├─ crates/
│  ├─ world-math/        # Pose6DoF, CameraIntrinsics, ImuPredictor
│  ├─ world-map/         # WorldMap, FloorLayer, ESDF, DynamicObstacle, Breadcrumbs
│  ├─ world-perception/  # Sensor image/depth boundary, depth->normals, DynamicTracker, Mock
│  ├─ world-localization/ # IMU-seeded point-to-plane depth odometry (ICP)
│  ├─ world-core/        # WorldEngine, WorldSnapshot, resolve_step, CSV session replay
│  ├─ world-ffi/         # C ABI (extern "C") + include/world_core.h + cbindgen.toml
│  └─ world-debug/       # CLI: симуляция, реплей, генератор тестовых сессий, экспорт OBJ
├─ platforms/
│  ├─ ios/WorldCoreBridge.swift
│  ├─ android/WorldCoreBridge.kt
│  └─ unity/WorldCoreNative.cs
└─ tools/
   └─ recorder-notes.md  # формат записи (video + frames.csv + imu.csv + poses.csv)
```

## Быстрый старт
```powershell
# Юнит-тесты и интеграционные тесты (включая C ABI)
cargo test --workspace

# Запуск симуляции + экспорт 3D-карты в .obj
cargo run -p world-debug -- --export-obj out/room.obj

# Генерация и прогон тестовой сессии реплея
cargo run -p world-debug -- --generate-sample-session out/sample_session --replay out/sample_session --export-obj out/replayed.obj

# Сборка релизной библиотеки (world_ffi.dll / libworld_ffi.a)
cargo build -p world-ffi --release
```

## Сборка под iOS и Android / Quest
```bash
# macOS (iOS)
rustup target add aarch64-apple-ios
cargo build -p world-ffi --release --target aarch64-apple-ios

# Android / Snapdragon XR
cargo ndk -t arm64-v8a build -p world-ffi --release
```
Подробный формат записи синхронных данных с камеры и IMU: `tools/recorder-notes.md`. Полная архитектура, ограничения и следующие этапы описаны в `ARCHITECTURE.md`.
