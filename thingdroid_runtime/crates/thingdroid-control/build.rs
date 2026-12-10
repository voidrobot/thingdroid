use std::env;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_ah_v6_core)");
    println!("cargo:rerun-if-env-changed=THINGDROID_DISABLE_REAL_HAL");
    println!("cargo:rerun-if-env-changed=AH_V6_CORE_LIB_DIR");

    let disabled = env::var("THINGDROID_DISABLE_REAL_HAL")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    if disabled {
        println!(
            "cargo:warning=THINGDROID_DISABLE_REAL_HAL is set; building simulation-only mode (RealHandHal disabled)"
        );
        return;
    }

    if let Ok(lib_dir) = env::var("AH_V6_CORE_LIB_DIR") {
        println!("cargo:rustc-link-search=native={lib_dir}");
        println!("cargo:rustc-link-lib=dylib=ah_v6_core");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir}");
        println!("cargo:rustc-cfg=has_ah_v6_core");
        return;
    }

    match pkg_config::Config::new()
        .atleast_version("0.3.0")
        .probe("ah_v6_core")
    {
        Ok(lib) => {
            for path in &lib.link_paths {
                println!("cargo:rustc-link-search=native={}", path.display());
            }
            println!("cargo:rustc-cfg=has_ah_v6_core");
        }
        Err(_) => {
            println!(
                "cargo:warning=ah_v6_core (>=0.3.0) not found via pkg-config; building simulation-only mode (RealHandHal disabled)"
            );
        }
    }
}
