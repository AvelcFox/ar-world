// Thin Unity C# P/Invoke wrapper for AR World Core (world_ffi).
// Place compiled library in Assets/Plugins/<platform>/ (world_ffi.dll / libworld_ffi.so / libworld_ffi.a).

using System;
using System.Runtime.InteropServices;

namespace ArWorldCore
{
    public enum SurfaceType : int
    {
        Unknown = 0,
        Floor = 1,
        Curb = 2,
        Stairs = 3,
        Ramp = 4,
        Wall = 5,
        Obstacle = 6,
    }

    public enum StepStatus : int
    {
        Allowed = 0,
        BlockedUnknown = 1,
        BlockedWall = 2,
        BlockedSteep = 3,
        BlockedDynamic = 4,
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct Pose6DoF
    {
        public float Px, Py, Pz;
        public float Qx, Qy, Qz, Qw;
        public float Vx, Vy, Vz;
        public double TimestampS;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct CameraIntrinsics
    {
        public float Fx, Fy, Cx, Cy;
        public uint Width, Height;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct FloorQueryResult
    {
        [MarshalAs(UnmanagedType.I1)] public bool Found;
        public float MinSafeY;
        public float NormalX, NormalY, NormalZ;
        public SurfaceType Surface;
        public float Confidence;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct StepResolution
    {
        public StepStatus Status;
        public float Rx, Ry, Rz;
        public SurfaceType Surface;
        public float FloorConfidence;
        [MarshalAs(UnmanagedType.I1)] public bool RequiresDropDown;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct WorldMapStats
    {
        public uint FloorCells;
        public uint MultiLayerCells;
        public uint WallCells;
    }

    public static class WorldCoreNative
    {
#if UNITY_IOS && !UNITY_EDITOR
        private const string LibName = "__Internal";
#else
        private const string LibName = "world_ffi";
#endif

        [DllImport(LibName)] public static extern IntPtr world_create_default();
        [DllImport(LibName)] public static extern void world_destroy(IntPtr handle);
        [DllImport(LibName)] public static extern void world_push_external_pose(IntPtr handle, Pose6DoF pose);
        [DllImport(LibName)] public static extern void world_push_frame(IntPtr handle, IntPtr rgbPtr, UIntPtr rgbLen, CameraIntrinsics intrinsics, double timestampS);
        [DllImport(LibName)] public static extern FloorQueryResult world_query_floor(IntPtr handle, float x, float z, float referenceY);
        [DllImport(LibName)] public static extern float world_query_wall_distance(IntPtr handle, float x, float z);
        [DllImport(LibName)] public static extern StepResolution world_resolve_step(IntPtr handle, float[] currentPos, float[] desiredPos, float maxStepUpM, float agentRadiusM);
        [DllImport(LibName)] public static extern WorldMapStats world_get_map_stats(IntPtr handle);
    }
}
