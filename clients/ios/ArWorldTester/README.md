# AR World Tester (iPhone 12 / iOS Client)

Тестовый iOS-клиент (SwiftUI + ARKit + SceneKit + CoreMotion), подключённый к универсальному Rust-ядру через C ABI (`world_core.h`).

Работает на **iPhone 12 без LiDAR** (и автоматически использует LiDAR/sceneDepth, если он есть на Pro-моделях).

## Что умеет
- **Включение/выключение слоёв в реальном времени:**
  - поверхности (пол / верхний уровень / бордюр / ступеньки / пандус);
  - стены и препятствия (`ESDF`);
  - след пользователя (`Breadcrumbs`);
  - динамические препятствия (люди / машины);
  - живой курсор проверки шага (`Safe-Step`: `Allowed / Wall / Dynamic / Steep / Unknown`);
  - сырые плоскости `ARKit` (для сравнения с картой ядра).
- **Панель настроек (`slider.horizontal.3`):**
  - прозрачность и радиус отрисовки оверлеев;
  - размер локальной карты, шаг сетки, мин. уверенность пола, высота камеры, интервал восприятия;
  - ограничения шага аватара (`maxStepUp`, `agentRadius`);
  - кнопка перезапуска карты с новыми параметрами.
- **Запись синхронных сессий:**
  - кнопка **«Запись»** сохраняет `frames.csv`, `imu.csv` и `poses.csv` в `Files → AR World Tester → ArWorldSessions/session_*/`;
  - папку можно сразу скопировать на ПК и прогнать через:
    ```powershell
    cargo run -p world-debug -- --replay path/to/session --export-obj out/room.obj
    ```

## Сборка на macOS (Xcode)
```bash
# 1. Собрать статическую библиотеку Rust-ядра для iOS
rustup target add aarch64-apple-ios
cargo build -p world-ffi --release --target aarch64-apple-ios

# 2. Положить libworld_ffi.a в Vendor/
mkdir -p clients/ios/ArWorldTester/Vendor
cp target/aarch64-apple-ios/release/libworld_ffi.a clients/ios/ArWorldTester/Vendor/

# 3. Сгенерировать Xcode-проект через XcodeGen
brew install xcodegen
cd clients/ios/ArWorldTester
xcodegen generate
open ArWorldTester.xcodeproj
```
В Xcode выбери свой **Team** (Signing & Capabilities), подключи iPhone 12 и нажми **Run**.
