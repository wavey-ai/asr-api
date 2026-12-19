use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=cuda/parakeet_tdt.cu");
    println!("cargo:rerun-if-changed=cuda/parakeet_tdt.h");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");

    let cuda_home = env::var("CUDA_HOME")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| {
            for cand in ["/usr/local/cuda-12.8", "/usr/local/cuda"] {
                if PathBuf::from(cand).join("bin/nvcc").is_file() {
                    return Some(cand.to_string());
                }
            }
            None
        })
        .unwrap_or_else(|| "/usr/local/cuda".to_string());

    let nvcc = PathBuf::from(&cuda_home).join("bin/nvcc");
    let arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "sm_89".to_string());
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let obj_path = out_dir.join("parakeet_tdt.o");
    let lib_path = out_dir.join("libparakeet_tdt_cuda.a");

    let status = Command::new(&nvcc)
        .args([
            "-O3",
            "--use_fast_math",
            "-std=c++17",
            &format!("-arch={arch}"),
            "-Xcompiler",
            "-fPIC",
            "-c",
            "cuda/parakeet_tdt.cu",
            "-o",
        ])
        .arg(&obj_path)
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke nvcc at {}: {e}", nvcc.display()));
    assert!(status.success(), "nvcc compilation failed");

    let ar_status = Command::new("ar")
        .args(["crus"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke ar");
    assert!(ar_status.success(), "ar failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=parakeet_tdt_cuda");
    println!("cargo:rustc-link-search=native={cuda_home}/lib64");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
