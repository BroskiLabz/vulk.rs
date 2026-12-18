#![cfg(feature = "cuda")]
use std::{
    error::Error,
    io::Write,
    path::PathBuf,
    process::{Command, Stdio},
};

#[test]
fn help_without_a_device() -> Result<(), Box<dyn Error>> {
    let result = Command::new(env!("CARGO_BIN_EXE_vulk"))
        .arg("--help")
        .output()?;
    assert!(result.status.success());
    assert!(String::from_utf8(result.stdout)?.contains("--prompt"));
    Ok(())
}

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
