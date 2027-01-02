use std::{error::Error, process::Command};
#[path = "common/smol.rs"]
mod smol;
#[cfg(feature = "cuda")]
use std::{io::Write, path::PathBuf, process::Stdio};

#[test]
#[ignore = "requires pinned SmolLM2 model"]
fn phase8_smol_cpu_cli() -> Result<(), Box<dyn Error>> {
    let (dir, case) = smol::case();
    let result = Command::new(env!("CARGO_BIN_EXE_vulk"))
        .args(["--backend", "cpu", "--model"])
        .arg(dir)
        .args(["--context", "64", "--max-new-tokens", "12", "--prompt"])
        .arg(case.prompt)
        .output()?;
    let stderr = String::from_utf8(result.stderr)?;
    assert!(result.status.success(), "{stderr}");
    assert_eq!(result.stdout, case.text.as_bytes());
    assert!(
        stderr.contains(&format!("Eos, {} committed IDs", case.ids.len())),
        "{stderr}"
    );
    Ok(())
}

#[test]
fn help_without_a_device() -> Result<(), Box<dyn Error>> {
    let result = Command::new(env!("CARGO_BIN_EXE_vulk"))
        .arg("--help")
        .output()?;
    assert!(result.status.success());
    assert!(String::from_utf8(result.stdout)?.contains("--backend"));
    Ok(())
}

#[test]
fn invalid_gguf_fails_before_device_initialization() -> Result<(), Box<dyn Error>> {
    let path = std::env::temp_dir().join(format!("vulk-cli-{}.gguf", std::process::id()));
    std::fs::write(&path, b"GGUF\x02\0\0\0")?;
    let check = |program: &str, args: &[&str]| -> Result<(), Box<dyn Error>> {
        let output = Command::new(program)
            .arg("--model")
            .arg(&path)
            .args(args)
            .env_remove("VULK_API_KEY")
            .output()?;
        let error = String::from_utf8(output.stderr)?;
        assert!(!output.status.success());
        assert!(error.contains("expected little-endian GGUF v3"), "{error}");
        Ok(())
    };
    check(env!("CARGO_BIN_EXE_vulk"), &["--backend", "cpu"])?;
    #[cfg(feature = "cuda")]
    check(env!("CARGO_BIN_EXE_vulk"), &["--backend", "cuda"])?;
    #[cfg(feature = "server")]
    check(env!("CARGO_BIN_EXE_vulk-server"), &["--port", "0"])?;
    std::fs::remove_file(path)?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires T4 and pinned 0.5B model"]
fn prompt_and_repl() -> Result<(), Box<dyn Error>> {
    let model = PathBuf::from(std::env::var("VULK_MODELS")?).join("0.5B");
    let command = || {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_vulk"));
        cmd.arg("--model")
            .arg(&model)
            .args(["--max-new-tokens", "12"]);
        cmd
    };
    let prompt = "What is the capital of France?";
    let result = command().args(["--prompt", prompt]).output()?;
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(result.stdout, b"The capital of France is Paris.");
    assert!(String::from_utf8(result.stderr)?.contains("Eos"));
    let mut child = command()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    writeln!(
        child.stdin.take().unwrap(),
        "{prompt}\nAnd Germany?\n/reset\n{prompt}\n/quit"
    )?;
    let result = child.wait_with_output()?;
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let text = String::from_utf8(result.stdout)?;
    assert!(text.starts_with("The capital of France is Paris.\n"));
    assert!(text.contains("Berlin"), "{text:?}");
    assert!(text.ends_with("The capital of France is Paris.\n"));
    assert!(!text.contains("<|"));
    Ok(())
}

#[test]
fn backend_and_precision_errors_precede_loading() -> Result<(), Box<dyn Error>> {
    for invalid in [
        "--weight-precision fp8",
        "--weight-precision packed-int8-g32 --quant-group-size 64",
        "--weight-precision packed-int4-g16",
        "--weight-precision packed-fp16",
        "--weight-precision int8 --weight-precision int4",
        "--quant-group-size 128",
        "--weight-precision int4 --quant-group-size 48",
        "--weight-precision int4 --quant-group-size 128 --quant-group-size 128",
        "--backend cpu --backend cpu",
        "--backend tpu",
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_vulk"))
            .args(["--model", "missing"])
            .args(invalid.split_whitespace())
            .output()?;
        assert!(!output.status.success());
        let error = String::from_utf8(output.stderr)?;
        assert!(
            !error.contains("I/O") && !error.contains("CUDA driver"),
            "{error}"
        );
    }
    Ok(())
}
