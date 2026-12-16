fn main() {
    if let Err(e) = versorc_moe::run() {
        eprintln!("\x1b[31m[ERROR] {}\x1b[0m", e);
        std::process::exit(1);
    }
}
