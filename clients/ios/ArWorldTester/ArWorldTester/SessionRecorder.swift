import AVFoundation
import CoreVideo
import Foundation
import simd

/// Writes synchronous session logs (`video.mp4`, `frames.csv`, `imu.csv`, `poses.csv`)
/// matching `tools/recorder-notes.md` so sessions can be replayed on PC and overlaid in Blender.
final class SessionRecorder {
    private(set) var isRecording = false
    private(set) var frameCount = 0
    private(set) var currentSessionURL: URL?

    private let writeQueue = DispatchQueue(label: "com.avelcfox.arworldtester.recorder", qos: .utility)
    private var framesHandle: FileHandle?
    private var imuHandle: FileHandle?
    private var posesHandle: FileHandle?
    private var startTimestamp: TimeInterval?

    // AVAssetWriter state (accessed only on `writeQueue`)
    private var assetWriter: AVAssetWriter?
    private var videoInput: AVAssetWriterInput?
    private var pixelBufferAdaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var videoStarted = false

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
            framesHandle = try createCSV(
                at: sessionURL.appendingPathComponent("frames.csv"),
                header: "timestamp_s,frame_idx,fx,fy,cx,cy,width,height\n"
            )
            imuHandle = try createCSV(
                at: sessionURL.appendingPathComponent("imu.csv"),
                header: "timestamp_s,ax,ay,az,gx,gy,gz\n"
            )
            posesHandle = try createCSV(
                at: sessionURL.appendingPathComponent("poses.csv"),
                header: "timestamp_s,px,py,pz,qx,qy,qz,qw\n"
            )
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
        isRecording = false
        let finishedURL = currentSessionURL

        let fH = framesHandle
        let iH = imuHandle
        let pH = posesHandle
        framesHandle = nil
        imuHandle = nil
        posesHandle = nil

        writeQueue.async { [weak self] in
            try? fH?.close()
            try? iH?.close()
            try? pH?.close()

            guard let self, let writer = self.assetWriter else { return }
            self.videoInput?.markAsFinished()
            let sem = DispatchSemaphore(value: 0)
            writer.finishWriting {
                sem.signal()
            }
            _ = sem.wait(timeout: .now() + 5.0)
            self.assetWriter = nil
            self.videoInput = nil
            self.pixelBufferAdaptor = nil
            self.videoStarted = false
        }

        return finishedURL
    }

    private func relativeTime(_ ts: TimeInterval) -> TimeInterval {
        if startTimestamp == nil {
            startTimestamp = ts
        }
        return max(0.0, ts - (startTimestamp ?? ts))
    }

    func recordFrame(intrinsics: CameraIntrinsics, pixelBuffer: CVPixelBuffer?, timestamp: TimeInterval) {
        guard isRecording, let handle = framesHandle else { return }
        let t = relativeTime(timestamp)
        let idx = frameCount
        frameCount += 1

        let line = String(
            format: "%.5f,%d,%.3f,%.3f,%.3f,%.3f,%u,%u\n",
            t, idx,
            intrinsics.fx, intrinsics.fy,
            intrinsics.cx, intrinsics.cy,
            intrinsics.width, intrinsics.height
        )
        writeQueue.async { [weak self] in
            self?.append(line, to: handle)
            if let pb = pixelBuffer, let self, let url = self.currentSessionURL {
                self.appendVideoFrame(pb, relativeTime: t, sessionURL: url)
            }
        }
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
        writeQueue.async { [weak self] in
            self?.append(line, to: handle)
        }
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
        writeQueue.async { [weak self] in
            self?.append(line, to: handle)
        }
    }

    // MARK: - AVAssetWriter (called exclusively on `writeQueue`)

    private func setupWriterIfNeeded(for pixelBuffer: CVPixelBuffer, sessionURL: URL) {
        guard assetWriter == nil else { return }
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let videoURL = sessionURL.appendingPathComponent("video.mp4")

        do {
            let writer = try AVAssetWriter(outputURL: videoURL, fileType: .mp4)
            let settings: [String: Any] = [
                AVVideoCodecKey: AVVideoCodecType.h264,
                AVVideoWidthKey: width,
                AVVideoHeightKey: height,
                AVVideoCompressionPropertiesKey: [
                    AVVideoAverageBitRateKey: 6_000_000,
                    AVVideoMaxKeyFrameIntervalKey: 30,
                ],
            ]
            let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
            input.expectsMediaDataInRealTime = true

            let sourceAttrs: [String: Any] = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                kCVPixelBufferWidthKey as String: width,
                kCVPixelBufferHeightKey as String: height,
            ]
            let adaptor = AVAssetWriterInputPixelBufferAdaptor(
                assetWriterInput: input,
                sourcePixelBufferAttributes: sourceAttrs
            )

            guard writer.canAdd(input) else { return }
            writer.add(input)
            writer.startWriting()

            self.assetWriter = writer
            self.videoInput = input
            self.pixelBufferAdaptor = adaptor
            self.videoStarted = false
        } catch {
            print("[SessionRecorder] Failed to initialize AVAssetWriter: \(error)")
        }
    }

    private func appendVideoFrame(_ pixelBuffer: CVPixelBuffer, relativeTime: TimeInterval, sessionURL: URL) {
        setupWriterIfNeeded(for: pixelBuffer, sessionURL: sessionURL)
        guard let writer = assetWriter,
              let input = videoInput,
              let adaptor = pixelBufferAdaptor else { return }

        let cmTime = CMTime(seconds: relativeTime, preferredTimescale: 600)
        if !videoStarted {
            writer.startSession(atSourceTime: cmTime)
            videoStarted = true
        }
        guard input.isReadyForMoreMediaData else { return }
        adaptor.append(pixelBuffer, withPresentationTime: cmTime)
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
