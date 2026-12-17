import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    // Inherit the version resolved by the root build so composite-build AGP overrides apply once.
    id("com.android.library")
    id("maven-publish")
}

group = providers.gradleProperty("GROUP").get()
version = providers.gradleProperty("VERSION_NAME").get()

android {
    namespace = "io.github.wluhwluh.separation.media3"
    compileSdk = 37

    defaultConfig {
        minSdk = 26
        consumerProguardFiles("consumer-rules.pro")
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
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
    jvmToolchain(21)
}

dependencies {
    api(project(":separation-core"))
    api(libs.media3.exoplayer)
    implementation(libs.androidx.datastore.preferences)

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
                artifactId = "separation-media3"
                pom {
                    name.set("media3-causal-separation: separation-media3")
                    description.set(
                        "Headless, UI-agnostic real-time causal vocal/accompaniment source separation " +
                            "integration for Jetpack Media3 (ExoPlayer).",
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
