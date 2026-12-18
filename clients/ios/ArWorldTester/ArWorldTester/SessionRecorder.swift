import Foundation
import simd

/// Writes synchronous CSV logs (`frames.csv`, `imu.csv`, `poses.csv`) matching
/// `tools/recorder-notes.md` so sessions can be replayed on PC with `world-debug --replay`.
final class SessionRecorder {
    private(set) var isRecording = false
    private(set) var frameCount = 0
    private(set) var currentSessionURL: URL?

    private var framesHandle: FileHandle?
    private var imuHandle: FileHandle?
    private var posesHandle: FileHandle?
    private var startTimestamp: TimeInterval?

    func start() -> URL? {
        guard !isRecording else { return currentSessionURL }

        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withFullDate, .withTime, .withDashSeparatorInDate]
        let stamp = formatter.string(from: Date()).replacingOccurrences(of: ":", with: "-")
        let sessionURL = docs
            .appendingPathComponent("ArWorldSessions", isDirectory: true)
            .appendingPathComponent("session_\(stamp)", isDirectory: true)

        do {
            try FileManager.default.createDirectory(at: sessionURL, withIntermediateDirectories: true)
            framesHandle = try createCSV(at: sessionURL.appendingPathComponent("frames.csv"),
                                         header: "timestamp_s,frame_idx,fx,fy,cx,cy,width,height\n")
            imuHandle = try createCSV(at: sessionURL.appendingPathComponent("imu.csv"),
                                      header: "timestamp_s,ax,ay,az,gx,gy,gz\n")
            posesHandle = try createCSV(at: sessionURL.appendingPathComponent("poses.csv"),
                                        header: "timestamp_s,px,py,pz,qx,qy,qz,qw\n")
            startTimestamp = nil
            frameCount = 0
            currentSessionURL = sessionURL
            isRecording = true
            return sessionURL
        } catch {
            print("[SessionRecorder] Failed to start: \(error)")
            return nil
        }
    }

    func stop() -> URL? {
        guard isRecording else { return nil }
        try? framesHandle?.close()
        try? imuHandle?.close()
        try? posesHandle?.close()
        framesHandle = nil
        imuHandle = nil
        posesHandle = nil
        isRecording = false
        return currentSessionURL
    }

    private func relativeTime(_ ts: TimeInterval) -> TimeInterval {
        if startTimestamp == nil {
            startTimestamp = ts
        }
        return ts - (startTimestamp ?? ts)
    }

    func recordFrame(intrinsics: CameraIntrinsics, timestamp: TimeInterval) {
        guard isRecording, let handle = framesHandle else { return }
        let t = relativeTime(timestamp)
        let line = String(
            format: "%.5f,%d,%.3f,%.3f,%.3f,%.3f,%u,%u\n",
            t, frameCount,
            intrinsics.fx, intrinsics.fy,
            intrinsics.cx, intrinsics.cy,
            intrinsics.width, intrinsics.height
        )
        frameCount += 1
        append(line, to: handle)
    }

    func recordPose(position: SIMD3<Float>, rotation: simd_quatf, timestamp: TimeInterval) {
        guard isRecording, let handle = posesHandle else { return }
        let t = relativeTime(timestamp)
        let line = String(
            format: "%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f\n",
            t,
            position.x, position.y, position.z,
            rotation.imag.x, rotation.imag.y, rotation.imag.z, rotation.real
        )
        append(line, to: handle)
    }

    func recordIMU(accel: SIMD3<Float>, gyro: SIMD3<Float>, timestamp: TimeInterval) {
        guard isRecording, let handle = imuHandle else { return }
        let t = relativeTime(timestamp)
        let line = String(
            format: "%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f\n",
            t,
            accel.x, accel.y, accel.z,
            gyro.x, gyro.y, gyro.z
        )
        append(line, to: handle)
    }

    private func createCSV(at url: URL, header: String) throws -> FileHandle {
        try header.write(to: url, atomically: true, encoding: .utf8)
        let handle = try FileHandle(forWritingTo: url)
        handle.seekToEndOfFile()
        return handle
    }

    private func append(_ string: String, to handle: FileHandle) {
        if let data = string.data(using: .utf8) {
            handle.write(data)
        }
    }
}
