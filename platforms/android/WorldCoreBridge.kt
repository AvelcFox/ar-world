// Thin Android / XR adapter contract for AR World Core (libworld_ffi.so).
// Build for arm64-v8a with cargo-ndk:
//   cargo ndk -t arm64-v8a build -p world-ffi --release

package ar.world.core

data class FloorHit(
    val found: Boolean,
    val minSafeY: Float,
    val surfaceType: Int,
    val confidence: Float,
)

class WorldCoreBridge {
    private var nativeHandle: Long = 0L

    init {
        System.loadLibrary("world_ffi")
    }

    // Wire these to a tiny JNI C wrapper calling include/world_core.h.
    external fun nativeCreateDefault(): Long
    external fun nativeDestroy(handle: Long)
    external fun nativePushExternalPose(
        handle: Long,
        px: Float, py: Float, pz: Float,
        qx: Float, qy: Float, qz: Float, qw: Float,
        timestampS: Double,
    )
    external fun nativeQueryFloor(handle: Long, x: Float, z: Float, referenceY: Float): FloorHit
    external fun nativeQueryWallDistance(handle: Long, x: Float, z: Float): Float
}
