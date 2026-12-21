fn main() {
    // The interpreter is a recursive tree walker; native front ends run it on a 256 MiB thread
    // stack, but WebAssembly has no threads, so the module's single stack is enlarged instead.
    if std::env::var("CARGO_CFG_TARGET_FAMILY").is_ok_and(|f| f.split(',').any(|f| f == "wasm")) {
        println!("cargo:rustc-link-arg=-zstack-size={}", 64 * 1024 * 1024);
    }
}
