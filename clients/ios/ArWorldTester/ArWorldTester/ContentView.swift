import SwiftUI

struct ContentView: View {
    @StateObject private var settings = WorldSettings()
    @StateObject private var telemetry = WorldTelemetry()
    @State private var showSettings = false
    private let controller = ARWorldController()

    var body: some View {
        ZStack {
            ARWorldView(settings: settings, telemetry: telemetry, controller: controller)
                .ignoresSafeArea()

            VStack {
                if settings.showStatsHUD {
                    topHUD
                        .padding(.top, 8)
                }

                Spacer()

                if telemetry.isRecording {
                    recordingBanner
                        .padding(.bottom, 6)
                }

                bottomControls
                    .padding(.bottom, 12)
            }
            .padding(.horizontal, 12)
        }
        .sheet(isPresented: $showSettings) {
            SettingsSheetView(settings: settings) {
                controller.reset()
            }
        }
    }

    private var topHUD: some View {
        HStack(spacing: 10) {
            hudBadge(title: "FPS", value: "\(telemetry.fps)")
            hudBadge(title: "Пол", value: "\(telemetry.floorCells)")
            hudBadge(title: "Слои", value: "\(telemetry.multiLayerCells)")
            hudBadge(title: "Стены", value: "\(telemetry.wallCells)")
            hudBadge(title: "3D voxels", value: "\(telemetry.voxelCount)")
            hudBadge(title: "Шаг", value: telemetry.lastStepStatus)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
    }

    private func hudBadge(title: String, value: String) -> some View {
        VStack(spacing: 1) {
            Text(title)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.caption.monospacedDigit().bold())
        }
    }

    private var recordingBanner: some View {
        HStack(spacing: 8) {
            Circle()
                .fill(.red)
                .frame(width: 8, height: 8)
            Text("Запись: \(telemetry.recordedFrames) кадров")
                .font(.caption.monospacedDigit().bold())
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .background(.ultraThinMaterial, in: Capsule())
    }

    private var bottomControls: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                quickToggle("Пол", icon: "square.grid.2x2.fill", isOn: $settings.showSurfaces)
                quickToggle("Стены", icon: "cube.fill", isOn: $settings.showWalls)
                quickToggle("След", icon: "point.topleft.down.curvedto.point.bottomright.up", isOn: $settings.showBreadcrumbs)
                quickToggle("Дин.", icon: "figure.walk", isOn: $settings.showDynamicObstacles)

                Button {
                    controller.toggleRecording()
                } label: {
                    Label(telemetry.isRecording ? "Стоп" : "Запись", systemImage: telemetry.isRecording ? "stop.circle.fill" : "record.circle")
                        .font(.caption.bold())
                        .padding(.horizontal, 12)
                        .padding(.vertical, 9)
                        .background(telemetry.isRecording ? Color.red.opacity(0.85) : Color.black.opacity(0.55), in: Capsule())
                        .foregroundStyle(.white)
                }

                Button {
                    controller.reset()
                } label: {
                    Image(systemName: "arrow.counterclockwise")
                        .font(.caption.bold())
                        .padding(10)
                        .background(Color.black.opacity(0.55), in: Circle())
                        .foregroundStyle(.white)
                }

                Button {
                    showSettings = true
                } label: {
                    Image(systemName: "slider.horizontal.3")
                        .font(.caption.bold())
                        .padding(10)
                        .background(Color.black.opacity(0.55), in: Circle())
                        .foregroundStyle(.white)
                }
            }
        }
    }

    private func quickToggle(_ title: String, icon: String, isOn: Binding<Bool>) -> some View {
        Button {
            isOn.wrappedValue.toggle()
        } label: {
            Label(title, systemImage: icon)
                .font(.caption.bold())
                .padding(.horizontal, 11)
                .padding(.vertical, 9)
                .background(isOn.wrappedValue ? Color.accentColor.opacity(0.85) : Color.black.opacity(0.55), in: Capsule())
                .foregroundStyle(.white)
        }
    }
}
