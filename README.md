# media3-causal-separation

Headless, UI-agnostic, real-time causal vocal/accompaniment source separation library for Android and Jetpack Media3 (`ExoPlayer`).

## Modules

- `:separation-core`: Causal streaming BS-LocoRG DSP (`1..24` channels, scale-equivariant No-AGC FP32 unit-RMS boundary, `lr_rel` + BS40 transient envelope, `0`-offset WOLA, exact rational polyphase Kaiser-sinc resampler), TFLite FlatBuffer I/O & custom-op contract preflight, model downloader/repository, and self-contained 4-ABI C++ NEON/SSE2 native DSP + XNNPACK runtime (`bs-locorg-cpu-runtime`, Apache-2.0, `~0.96 MiB` gzipped across all 4 ABIs). Zero Media3, zero UI, and zero Google Play Services dependencies.
- `:separation-media3`: Drop-in Media3 real-time `ForwardingAudioSink` + `TrackSelector` integration preserving downstream `AudioProcessor`s (`ReplayGain`, `Balance`, `SkipSilence`, `Sonic`), `AudioEffect`/EQ sessions, `audioFloatOutput`, gapless transitions, paused in-memory stem/dry remix, paused zero-offset refill, and calibrated low-latency live blend mixing, plus a DI-free headless controller. Zero UI and zero localized string resources.

## Model Source Policy (Host-Specified)

This library freezes the **model I/O, custom-op, and DSP contract** (`causal-bs-locorg-v2`, `L = 4` causal lookahead / `3,584`-sample `~81.27 ms` algorithmic delay), **without hardcoding any default model download URL or SHA-256**. Host applications must explicitly supply a `PinnedReleaseModelSpec` (or pass `null` when supporting only custom URL / local file import).

Models must be exported with `--runtime-preset custom` (containing single-partition `BsLocoRGMinGruScan` and `BsLocoRGRope` ops and FlatBuffer `Model.description` matching `causal-bs-locorg-v2;la=4`), for example:

```kotlin
val modelSpec = PinnedReleaseModelSpec(
    modelId = "bs-locorg-la4-200kT-custom-fp16",
    contractId = BsLocoRgModelContract.CONTRACT_ID,
    releaseTag = "causal-bs-locorg-v2",
    assetFileName = "bs-locorg-la4-200kT-custom-fp16.tflite",
    primaryUrl = "https://github.com/WluhWluh/bss-tflite/releases/download/causal-bs-locorg-v2/bs-locorg-la4-200kT-custom-fp16.tflite",
    expectedByteSize = 2_664_928L,
    expectedSha256 = "858a2e44b312e84ac54f9bb912dfff82cd124a7908a0950bb0277886c8d664d9",
)
```

## Quick Start (Media3 / ExoPlayer)

The API uses a single orthogonal model for both single-player and multi-player hosts: one global `SourceSeparationPlaybackHooks` coordinator and one `SeparationPlaybackBinding` per `ExoPlayer` instance. All bindings share a single native inference session, model weight allocation, and worker thread; recurrent-cache slots start at **1 slot (`~0.9 MiB`)** and grow lazily on demand (up to `24` channel pairs) without clearing warm caches.

```kotlin
val separation = Media3SourceSeparation.create(
    context = applicationContext,
    config = Media3SourceSeparationConfig(
        pinnedModelSpec = modelSpec, // or null for custom URL / local import only
    ),
)
val hooks = separation.playbackHooks
val binding = hooks.createBinding(isPrimary = true)

val renderersFactory = object : DefaultRenderersFactory(context) {
    override fun buildAudioSink(
        context: Context,
        enableFloatOutput: Boolean,
        enableAudioOutputPlaybackParams: Boolean,
    ): AudioSink {
        val baseSink = DefaultAudioSink.Builder(context)
            .setAudioProcessors(arrayOf(/* your AudioProcessors */))
            .setEnableFloatOutput(enableFloatOutput)
            .setEnableAudioOutputPlaybackParameters(enableAudioOutputPlaybackParams)
            .build()
        return binding.wrapAudioSink(baseSink)
    }
}

val player = ExoPlayer.Builder(context, renderersFactory)
    .setTrackSelector(binding.createTrackSelector(context))
    .build()
binding.attachPlayer(player)
```

### Multi-Deck Crossfade & Dynamic Multi-Player Support

For dual-deck crossfade engines (e.g. `playerA` / `playerB` role swaps) or dynamic secondary players, create one `SeparationPlaybackBinding` per `ExoPlayer`:

```kotlin
val deckA = hooks.createBinding(isPrimary = true)
val deckB = hooks.createBinding(isPrimary = false)

// Wire each deck's RenderersFactory.buildAudioSink() via deckA.wrapAudioSink(...) / deckB.wrapAudioSink(...)
// and each ExoPlayer.Builder via deckA.createTrackSelector(context) / deckB.createTrackSelector(context).
deckA.attachPlayer(playerA)
deckB.attachPlayer(playerB)

// When decks swap roles during a crossfade:
deckB.markAsPrimary()

// When a standby/outgoing player is released or rebuilt (also auto-closed idempotently on AudioSink.release()):
deckA.close()
```

### Integration Notes

- **JVM Target**: Both modules build with JDK 21 toolchain while emitting **JVM 17 bytecode**, supporting both JVM 17 and JVM 21 host projects.
- **Audio Offload**: Combine user offload preference with `hooks.isAudioOffloadBlocked` via `effectiveAudioOffloadFlow(...)` (automatically aggregated across all active bindings).
- **External Route Blocking**: Call `hooks.setExternalBlock(reason, active)` with `SeparationExternalBlockReason.BIT_PERFECT`, `REMOTE_OUTPUT`, or `HOST_POLICY` (reflected in `state.externalBlockReasons` / `state.isExternallyBlocked` and surfaced via `SeparationPlaybackEvent.ExternalRouteBlocked(reason)`).
- **Audio Route Changes**: By default (`autoMonitorAudioRouteChanges = true`), attaching a player registers an `AudioManager.AudioDeviceCallback` and unregisters it on `release()`. Hosts with custom active-route observers can additionally call `hooks.onAudioRouteChanged()`.
- **Custom `DefaultTrackSelector` Subclasses**: Compose `SeparationTrackSelectorHelper` in your own `DefaultTrackSelector` subclass and register it per player with `binding.attachTrackBridge(helper)`.
- **Custom Software PCM Decoders**: Supply `localPcmDecoderProbe = LocalPcmDecoderProbe { mime -> ... }` in `Media3SourceSeparationConfig`. Optional Media3/Jellyfin FFmpeg decoder libraries are detected safely via reflection by default (`useReflectiveFfmpegFallback = true`).
- **User Notifications & Localization**: Collect `hooks.playbackEvents` and map each `SeparationPlaybackEvent` to localized UI feedback in the host app.
- **Lifecycle**: Call `binding.close()` when disposing an individual player (also triggered automatically and idempotently by `AudioSink.release()`), `hooks.release()` when tearing down the player service, and `separation.close()` when disposing the facade.

## Building from Source (Composite Build / F-Droid)

In your app's `settings.gradle.kts`, include this repository (e.g. via Git Submodule) using Gradle Composite Build:

```kotlin
includeBuild("third_party/media3-causal-separation") {
    dependencySubstitution {
        substitute(module("io.github.wluhwluh:separation-core")).using(project(":separation-core"))
        substitute(module("io.github.wluhwluh:separation-media3")).using(project(":separation-media3"))
    }
}
```

If the host project uses a different AGP version than this repository's `gradle/libs.versions.toml`, set `systemProp.separation.agpVersion=<host-agp-version>` in the host's root `gradle.properties` (or pass `-Pseparation.agpVersion=<host-agp-version>`) so AGP's single-version rule is satisfied without editing the submodule.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
