# Keep optional Media3/Jellyfin FFmpeg decoder probe targets if bundled by the host app,
# while allowing hosts without media3-ffmpeg-decoder to omit them cleanly.
-dontwarn androidx.media3.decoder.ffmpeg.FfmpegLibrary
-keep class androidx.media3.decoder.ffmpeg.FfmpegLibrary {
    public static boolean isAvailable();
    public static boolean supportsFormat(java.lang.String);
}
