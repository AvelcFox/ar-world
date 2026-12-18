# AR World Core (Rust)

Универсальное кроссплатформенное пространственное ядро для AR-миров на чистом Rust с экспортом через C ABI (`world_core.h`).

Подходит для смартфонов (включая **iPhone 12 без LiDAR**), Android, **Meta Quest 3S**, лёгких 6DoF AR-очков и любых движков (**Unity, Unreal, Godot, Swift, Kotlin**).

## Возможности
- **Многослойная карта высот (`Multi-layer Heightmap`)**: до 3 уровней поверхности в одной клетке `(x, z)` (пол, бордюр, ступенька, стол/балкон, «пол ниже пола»).
- **Разделение статики и динамики**: классы `Person / Car / Bike` **не пишутся** в статическую карту и не оставляют «стен-призраков».
- **Кластеризация и трекинг динамики**: `DynamicTracker` оценивает ID и скорость движущихся препятствий в м/с.
- **2D `ESDF`**: мгновенный расчёт расстояния до ближайшей стены или препятствия.
- **Анти-провалы (`resolve_step`)**: безопасная проверка шага для любого персонажа (упор в пол, блокировка стен, неизвестных зон, динамики и определение спрыгивания).
- **Буфер окклюзии**: компактная карта глубины + маска динамики для перекрытия виртуальных объектов реальными людьми.
- **Проверенный след (`Breadcrumbs`)**: история реального пути пользователя.
- **Реплей сессий и экспорт в 3D `.obj`**: вся отладка проходит на ПК без постоянной пересборки мобильного приложения.

## Структура
```text
ar-world/
├─ crates/
│  ├─ world-math/        # Pose6DoF, CameraIntrinsics, ImuPredictor
│  ├─ world-map/         # WorldMap, FloorLayer, ESDF, DynamicObstacle, Breadcrumbs
│  ├─ world-perception/  # PerceptionBackend, depth->normals, DynamicTracker, OcclusionBuffer, Mock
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

## Сборка под iOS (iPhone 12) и Android / Quest
```bash
# macOS (iOS)
rustup target add aarch64-apple-ios
cargo build -p world-ffi --release --target aarch64-apple-ios

# Android / Snapdragon XR
cargo ndk -t arm64-v8a build -p world-ffi --release
```
Подробный формат записи синхронных данных с камеры и IMU: `tools/recorder-notes.md`.
