import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    // Inherit the version resolved by the root build so composite-build AGP overrides apply once.
    id("com.android.library")
    id("maven-publish")
}

group = providers.gradleProperty("GROUP").get()
version = providers.gradleProperty("VERSION_NAME").get()

val overrideNdkVersion = providers.gradleProperty("separation.ndkVersion").orNull
    ?.trim()?.takeIf { it.isNotEmpty() }
    ?: providers.systemProperty("separation.ndkVersion").orNull
        ?.trim()?.takeIf { it.isNotEmpty() }

android {
    namespace = "io.github.wluhwluh.separation.core"
    compileSdk = 37
    ndkVersion = overrideNdkVersion ?: "30.0.16248370"

    defaultConfig {
        minSdk = 26
        consumerProguardFiles("consumer-rules.pro")
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        ndk {
            abiFilters += listOf("arm64-v8a", "armeabi-v7a", "x86_64", "x86")
        }

        externalNativeBuild {
            cmake {
                arguments(
                    "-DANDROID_STL=c++_static",
                    "-DBS_LOCORG_BUILD_CLI=OFF",
                    "-DBS_LOCORG_JNI_PREFIX=Java_io_github_wluhwluh_separation_core_runtime_BsLocoRgNativeSessionJni",
                )
                targets("bs_locorg_cpu")
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
        }
    }

    publishing {
        singleVariant("release") {
            withSourcesJar()
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    lint {
        abortOnError = true
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
        optIn.add("kotlin.RequiresOptIn")
    }
}

dependencies {
    api(libs.kotlinx.coroutines.android)

    testImplementation(libs.junit)
    androidTestImplementation(libs.junit)
    androidTestImplementation(libs.androidx.test.runner)
    androidTestImplementation(libs.androidx.test.ext.junit)
}

afterEvaluate {
    publishing {
        publications {
            register<MavenPublication>("release") {
                from(components["release"])
                artifactId = "separation-core"
                pom {
                    name.set("media3-causal-separation: separation-core")
                    description.set(
                        "Pure Kotlin causal streaming DSP (1..24 channels), TFLite contract preflight, " +
                            "in-memory/file model sources, and self-contained 4-ABI CPU inference runtime for Android.",
                    )
                    url.set("https://github.com/WluhWluh/media3-causal-separation")
                    licenses {
                        license {
                            name.set("The Apache Software License, Version 2.0")
                            url.set("https://www.apache.org/licenses/LICENSE-2.0.txt")
                            distribution.set("repo")
                        }
                    }
                    developers {
                        developer {
                            id.set("WluhWluh")
                            name.set("WluhWluh")
                            url.set("https://github.com/WluhWluh")
                        }
                    }
                    scm {
                        url.set("https://github.com/WluhWluh/media3-causal-separation")
                        connection.set("scm:git:https://github.com/WluhWluh/media3-causal-separation.git")
                        developerConnection.set("scm:git:ssh://git@github.com/WluhWluh/media3-causal-separation.git")
                    }
                }
            }
        }
    }
}
