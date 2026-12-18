import SwiftUI

/// Settings sheet exposing visual surface toggles and `WorldConfig` parameters.
struct SettingsSheetView: View {
    @ObservedObject var settings: WorldSettings
    let onApplyEngineConfig: () -> Void
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Form {
                Section("Отображение слоёв (AR Overlay)") {
                    Toggle("Поверхности (пол / уровни / бордюр)", isOn: $settings.showSurfaces)
                    Toggle("Стены и препятствия (ESDF)", isOn: $settings.showWalls)
                    Toggle("След пользователя (Breadcrumbs)", isOn: $settings.showBreadcrumbs)
                    Toggle("Динамика (люди / машины)", isOn: $settings.showDynamicObstacles)
                    Toggle("Курсор проверки шага (Safe-Step)", isOn: $settings.showSafeStepCursor)
                    Toggle("Сырые плоскости ARKit", isOn: $settings.showARKitPlanes)
                    Toggle("Верхний HUD телеметрии", isOn: $settings.showStatsHUD)

                    VStack(alignment: .leading) {
                        Text("Прозрачность оверлеев: \(Int(settings.overlayOpacity * 100))%")
                            .font(.subheadline)
                        Slider(value: $settings.overlayOpacity, in: 0.15...1.0, step: 0.05)
                    }

                    VStack(alignment: .leading) {
                        Text("Радиус отрисовки: \(String(format: "%.1f", settings.renderRadiusM)) м")
                            .font(.subheadline)
                        Slider(value: $settings.renderRadiusM, in: 1.5...6.0, step: 0.5)
                    }
                }

                Section("Параметры ядра AR World Core") {
                    VStack(alignment: .leading) {
                        Text("Размер локальной карты: \(Int(settings.mapSizeM))×\(Int(settings.mapSizeM)) м")
                            .font(.subheadline)
                        Slider(value: $settings.mapSizeM, in: 6.0...20.0, step: 2.0)
                    }

                    VStack(alignment: .leading) {
                        Text("Шаг сетки: \(Int(settings.cellResolutionM * 100)) см")
                            .font(.subheadline)
                        Slider(value: $settings.cellResolutionM, in: 0.05...0.25, step: 0.05)
                    }

                    VStack(alignment: .leading) {
                        Text("Мин. уверенность пола: \(String(format: "%.2f", settings.minFloorConfidence))")
                            .font(.subheadline)
                        Slider(value: $settings.minFloorConfidence, in: 0.1...0.9, step: 0.05)
                    }

                    VStack(alignment: .leading) {
                        Text("Высота камеры над полом: \(String(format: "%.2f", settings.eyeHeightM)) м")
                            .font(.subheadline)
                        Slider(value: $settings.eyeHeightM, in: 0.8...2.1, step: 0.05)
                    }

                    VStack(alignment: .leading) {
                        Text("Интервал восприятия: \(Int(settings.perceptionIntervalMs)) мс")
                            .font(.subheadline)
                        Slider(value: $settings.perceptionIntervalMs, in: 50.0...250.0, step: 10.0)
                    }

                    Button("Применить и перезапустить карту") {
                        onApplyEngineConfig()
                        dismiss()
                    }
                    .fontWeight(.semibold)
                }

                Section("Ограничения шага аватара (Safe-Step)") {
                    VStack(alignment: .leading) {
                        Text("Макс. шаг вверх: \(String(format: "%.2f", settings.maxStepUpM)) м")
                            .font(.subheadline)
                        Slider(value: $settings.maxStepUpM, in: 0.10...0.60, step: 0.05)
                    }

                    VStack(alignment: .leading) {
                        Text("Радиус аватара: \(String(format: "%.2f", settings.agentRadiusM)) м")
                            .font(.subheadline)
                        Slider(value: $settings.agentRadiusM, in: 0.10...0.60, step: 0.05)
                    }
                }

                Section {
                    Button("Сбросить настройки по умолчанию", role: .destructive) {
                        settings.resetDefaults()
                    }
                }
            }
            .navigationTitle("Настройки AR World")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Готово") { dismiss() }
                }
            }
        }
    }
}
