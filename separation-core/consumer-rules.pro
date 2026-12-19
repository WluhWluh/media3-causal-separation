# Keep JNI bridge class and native entry points matching libbs_locorg_cpu.so exports.
-keep class io.github.wluhwluh.separation.core.runtime.BsLocoRgNativeSessionJni {
    native <methods>;
}
