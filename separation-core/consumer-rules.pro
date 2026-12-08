# Keep JNI bridge class and native entry points matching libbs_tfc_tdf_cpu.so exports.
-keep class io.github.wluhwluh.separation.core.runtime.BsTfcTdfNativeSessionJni {
    native <methods>;
}
